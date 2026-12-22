# -*- coding: utf-8 -*-
"""Lossless, unpaired four-point device telemetry. Never supplies model inputs."""
import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import statistics
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from fastapi import File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from openpyxl import load_workbook

from .capture import dumps, text
from .store import now
from .process_runs import put_run, runs

VERSION = "four-point-telemetry-1.0.0"
ZONE = timezone(timedelta(hours=8))
MAX_BYTES = 30 * 1024 * 1024
MAX_ROWS = 300000
CHANNELS = ("point_1", "point_2", "point_3", "point_4")
ALIASES = {
    "SJ": "observed_at", "时间戳": "observed_at", "采样时间": "observed_at",
    "测试点1": "point_1", "测试点2": "point_2", "测试点3": "point_3", "测试点4": "point_4",
}
SCOPE = "设备四测点观测独立归档，未与单板或表号配对，不自动推算单台反馈特征，也不判定产品合格。"


def raw_value(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def parse_time(value):
    flags = []
    if isinstance(value, datetime):
        stamp = value
    else:
        try:
            stamp = datetime.fromisoformat(str(value or "").strip().replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None, ["invalid_time"]
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=ZONE)
        flags.append("timezone_assumed_Asia_Shanghai")
    stamp = stamp.astimezone(ZONE)
    if stamp > datetime.now(ZONE) + timedelta(minutes=5):
        flags.append("future_time")
    return stamp.isoformat(timespec="microseconds"), flags


def parse_number(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "missing"
    if isinstance(value, bool) or str(value).lstrip().startswith("="):
        return None, "invalid"
    try:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError()
        return result, ""
    except (ValueError, TypeError, OverflowError):
        return None, "invalid"


def iter_source(data, name, sheet=""):
    """Read formulas as text and retain unknown columns, source sheet and row."""
    if name.lower().endswith(".csv"):
        try:
            reader = csv.reader(io.StringIO(data.decode("utf-8-sig")))
            header = next(reader, [])
            yield "CSV", header, enumerate(reader, 2)
        except UnicodeDecodeError as exc:
            raise ValueError("CSV 须为 UTF-8 编码") from exc
        return
    if not name.lower().endswith(".xlsx"):
        raise ValueError("设备温度接入支持 .xlsx 或 UTF-8 .csv")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if len(archive.infolist()) > 2000 or sum(x.file_size for x in archive.infolist()) > 250 * 1024 * 1024:
                raise ValueError("Excel 解压大小超限")
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=False, keep_links=False)
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("无法读取 Excel 文件") from exc
    try:
        if sheet:
            if sheet not in workbook.sheetnames:
                raise ValueError("指定工作表不存在")
            worksheet = workbook[sheet]
        elif "SQL Results" in workbook.sheetnames:
            worksheet = workbook["SQL Results"]
        elif len(workbook.worksheets) == 1:
            worksheet = workbook.worksheets[0]
        else:
            raise ValueError("工作簿包含多张表，请明确指定工作表名")
        iterator = worksheet.iter_rows(values_only=True)
        yield worksheet.title, list(next(iterator, [])), enumerate(iterator, 2)
    finally:
        workbook.close()


def parse_rows(data, name, sheet=""):
    result = []
    for sheet_name, header, iterator in iter_source(data, name, sheet):
        original_names = [str(x).strip() if x is not None else "" for x in header]
        # Some equipment exports have an unnamed leading row-number column.
        # Preserve it by positional name while keeping the exact source bytes.
        unnamed = [i for i, value in enumerate(original_names) if not value]
        names = [value or f"__unnamed_column_{i+1}" for i, value in enumerate(original_names)]
        if not names or len(set(names)) != len(names):
            raise ValueError("表头不可重名")
        canonical = [ALIASES.get(x, x) for x in names]
        if len(set(canonical)) != len(canonical):
            raise ValueError("表头含冲突的同义列，请核对时间和测点列")
        if not set(CHANNELS + ("observed_at",)).issubset(canonical):
            raise ValueError("缺少时间或四测点列，需 SJ/observed_at 和测试点1至4/point_1至4")
        for source_row, values in iterator:
            if all(x in (None, "") for x in values):
                continue
            if len(result) >= MAX_ROWS:
                raise ValueError(f"单次最多接入 {MAX_ROWS} 行")
            if len(values) > len(names) and any(x not in (None, "") for x in values[len(names):]):
                raise ValueError(f"第 {source_row} 行存在无表头数据")
            values = list(values)[:len(names)] + [None] * max(0, len(names) - len(values))
            source = {k: raw_value(v) for k, v in zip(names, values)}
            row = dict(zip(canonical, values))
            observed, flags = parse_time(row["observed_at"])
            flags.extend(f"unnamed_header_column_{i+1}" for i in unnamed)
            numbers = []
            for key in CHANNELS:
                value, issue = parse_number(row[key])
                numbers.append(value)
                if issue:
                    flags.append(issue + "_" + key)
            result.append({"ordinal": len(result) + 1, "sheet": sheet_name, "source_row": source_row,
                           "observed_at": observed, "values": numbers, "raw": source, "flags": flags})
    if not result:
        raise ValueError("文件没有数据行")
    return result


def audit_rows(rows):
    by_time = defaultdict(list)
    backwards = 0
    previous = None
    for row in rows:
        stamp = row["observed_at"]
        if stamp:
            by_time[stamp].append(row)
            if previous and stamp < previous:
                backwards += 1
                row["flags"].append("source_time_backwards")
            previous = stamp
    duplicate_groups = conflict_groups = duplicate_rows = 0
    for group in by_time.values():
        if len(group) < 2:
            continue
        duplicate_groups += 1
        duplicate_rows += len(group)
        distinct = {tuple(x["values"]) for x in group}
        conflict = len(distinct) > 1
        conflict_groups += int(conflict)
        for row in group:
            row["flags"].append("conflicting_timestamp" if conflict else "repeated_timestamp")
    times = sorted(stamp for stamp in by_time for _ in by_time[stamp])
    intervals = [(datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() for a, b in zip(times, times[1:])]
    counts = Counter(flag for row in rows for flag in row["flags"])
    summary = {}
    for index, key in enumerate(CHANNELS):
        values = [row["values"][index] for row in rows if row["values"][index] is not None]
        summary[key] = {"valid_count": len(values), "missing_count": counts["missing_" + key],
                        "invalid_count": counts["invalid_" + key],
                        "minimum": min(values) if values else None,
                        "median": statistics.median(values) if values else None,
                        "maximum": max(values) if values else None}
    return {"rows": len(rows), "date_count": len({t[:10] for t in times}),
            "start": times[0] if times else None, "end": times[-1] if times else None,
            "source_time_backwards": backwards, "duplicate_time_groups": duplicate_groups,
            "conflicting_time_groups": conflict_groups, "duplicate_time_rows": duplicate_rows,
            "missing_any_rows": sum(any(v is None for v in row["values"]) for row in rows),
            "invalid_time_rows": counts["invalid_time"],
            "median_sorted_interval_seconds": statistics.median(intervals) if intervals else None,
            "flag_counts": dict(counts), "channels": summary,
            "note": "统计保留同秒冲突及原始行序，缺失不填充，读数分位与极值均不作为产品合格界限。"}


class Telemetry:
    def __init__(self, store, origin_check):
        self.store = store
        self.origin_check = origin_check

    def initialize(self):
        with self.store.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS process_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,origin TEXT NOT NULL,
                    created TEXT NOT NULL,payload TEXT NOT NULL,image BLOB,mime TEXT
                );
                CREATE TABLE IF NOT EXISTS telemetry_uploads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                    sha256 TEXT NOT NULL, metadata_hash TEXT NOT NULL, content BLOB NOT NULL,
                    metadata TEXT NOT NULL, audit TEXT NOT NULL, status TEXT NOT NULL,
                    operator TEXT NOT NULL, origin TEXT NOT NULL, created TEXT NOT NULL,
                    committed_at TEXT, supersedes INTEGER,
                    UNIQUE(sha256,metadata_hash)
                );
                CREATE TABLE IF NOT EXISTS telemetry_samples (
                    upload_id INTEGER NOT NULL, ordinal INTEGER NOT NULL, sheet TEXT NOT NULL,
                    source_row INTEGER NOT NULL, observed_at TEXT, point_1 REAL, point_2 REAL,
                    point_3 REAL, point_4 REAL, raw TEXT NOT NULL, flags TEXT NOT NULL,
                    PRIMARY KEY(upload_id,ordinal)
                );
                CREATE INDEX IF NOT EXISTS telemetry_time ON telemetry_samples(upload_id,observed_at);
            """)

    def upload(self, data, name, operator, origin, device_id="", line_id="", lane_id="",
               unit="", sensor_object="unknown", sheet="", layout_ref="", supersedes=None):
        origin = self.origin_check(origin)
        operator = text(operator, 80)
        if not operator:
            raise ValueError("请填写归档记录人")
        if unit not in ("degC", "unverified"):
            raise ValueError("请明确选择摄氏度或单位待核对")
        if sensor_object not in ("unknown", "fixed_environment", "board_thermocouple", "equipment_feedback"):
            raise ValueError("测量对象无效")
        if not data or len(data) > MAX_BYTES:
            raise ValueError("原文件须非空且不超过 30 MB")
        name = Path(str(name).replace("\\", "/")).name[:180] or "设备原文件"
        metadata = {"device_id": text(device_id, 120), "line_id": text(line_id, 120),
                    "lane_id": text(lane_id, 120), "unit": unit, "sensor_object": sensor_object,
                    "sheet": text(sheet, 120), "layout_ref": text(layout_ref, 500),
                    "timezone_for_naive_times": "Asia/Shanghai", "product_link": "unpaired",
                    "model_mapping": "none", "schema_version": VERSION, "origin": origin}
        if supersedes not in (None, ""):
            try:
                supersedes = int(supersedes)
            except (ValueError, TypeError) as exc:
                raise ValueError("更正来源须为已有设备文件编号") from exc
            with self.store.db() as db:
                old = db.execute("SELECT origin FROM telemetry_uploads WHERE id=?", (supersedes,)).fetchone()
            if not old or old[0] != origin:
                raise ValueError("更正来源不存在或数据来源不一致")
        else:
            supersedes = None
        metadata["supersedes"] = supersedes
        digest = hashlib.sha256(data).hexdigest()
        fingerprint = hashlib.sha256(dumps(metadata).encode("utf-8")).hexdigest()
        with self.store.db() as db:
            found = db.execute("SELECT id FROM telemetry_uploads WHERE sha256=? AND metadata_hash=?", (digest, fingerprint)).fetchone()
        if found:
            return self.info(found[0])
        try:
            rows = parse_rows(data, name, sheet)
            audit = audit_rows(rows)
            status = "staged"
        except Exception as exc:
            rows = []
            audit = {"rows": 0, "error": str(exc) if isinstance(exc, ValueError) else "解析失败，原文件已保存供核查"}
            status = "needs_review"
        audit["unverified_metadata"] = [k for k in ("device_id", "line_id", "lane_id", "layout_ref") if not metadata[k]]
        if unit == "unverified":
            audit["unverified_metadata"].append("unit")
        if sensor_object == "unknown":
            audit["unverified_metadata"].append("sensor_object")
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            # Recheck after parsing so simultaneous imports remain idempotent.
            found = db.execute("SELECT id FROM telemetry_uploads WHERE sha256=? AND metadata_hash=?", (digest, fingerprint)).fetchone()
            if found:
                uid = found[0]
            else:
                uid = db.execute("""INSERT INTO telemetry_uploads
                    (name,sha256,metadata_hash,content,metadata,audit,status,operator,origin,created,supersedes)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (name, digest, fingerprint, data, dumps(metadata), dumps(audit), status, operator, origin, now(), supersedes)).lastrowid
                db.executemany("INSERT INTO telemetry_samples VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    ((uid, row["ordinal"], row["sheet"], row["source_row"], row["observed_at"], *row["values"],
                      dumps(row["raw"]), dumps(row["flags"])) for row in rows))
        return self.info(uid)

    def info(self, uid, page=1):
        with self.store.db() as db:
            row = db.execute("SELECT id,name,sha256,metadata,audit,status,operator,origin,created,committed_at,supersedes FROM telemetry_uploads WHERE id=?", (uid,)).fetchone()
            if not row:
                raise ValueError("设备原文件不存在")
            samples = [dict(x) for x in db.execute("SELECT * FROM telemetry_samples WHERE upload_id=? ORDER BY ordinal LIMIT 50 OFFSET ?", (uid, (page - 1) * 50))]
        result = dict(row)
        result["metadata"] = json.loads(result["metadata"])
        result["audit"] = json.loads(result["audit"])
        for sample in samples:
            sample["raw"] = json.loads(sample["raw"])
            sample["flags"] = json.loads(sample["flags"])
        return {**result, "preview": samples, "page": page, "scope": SCOPE}

    def listing(self):
        with self.store.db() as db:
            rows = [dict(x) for x in db.execute("SELECT id,name,sha256,status,origin,created,metadata,audit FROM telemetry_uploads ORDER BY id DESC LIMIT 100")]
            total = db.execute("SELECT COUNT(*) FROM telemetry_uploads").fetchone()[0]
        for row in rows:
            row["metadata"] = json.loads(row["metadata"])
            row["audit"] = json.loads(row["audit"])
        return {"total": total, "items": rows, "scope": SCOPE}

    def commit(self, uid):
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status,origin FROM telemetry_uploads WHERE id=?", (uid,)).fetchone()
            if not row:
                raise ValueError("设备原文件不存在")
            self.origin_check(row["origin"])
            if row["status"] == "needs_review":
                raise ValueError("文件解析失败，原件已保存，请核对后提交更正文件")
            if row["status"] == "committed":
                return {"committed": False, "id": uid, "scope": SCOPE}
            db.execute("UPDATE telemetry_uploads SET status='committed',committed_at=? WHERE id=?", (now(), uid))
        return {"committed": True, "id": uid, "scope": SCOPE}

    def export(self):
        """One read snapshot. JSONL retains source order, raw values and flags."""
        output = io.BytesIO()
        with self.store.db() as db, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            db.execute("BEGIN")
            reports=[]
            for row in db.execute("SELECT * FROM process_runs ORDER BY id"):
                item=dict(row)
                image=item.pop('image')
                item['payload']=json.loads(item['payload'])
                if image:
                    ext='png' if item['mime']=='image/png' else 'jpg'
                    item['image_path']=f"boards/{item['id']}.{ext}"
                    archive.writestr(item['image_path'],image)
                reports.append(item)
            archive.writestr('process_runs.json',dumps(reports))
            metadata = []
            for row in db.execute("SELECT * FROM telemetry_uploads ORDER BY id"):
                item = dict(row)
                data = item.pop("content")
                item["metadata"] = json.loads(item["metadata"])
                item["audit"] = json.loads(item["audit"])
                safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", item["name"])
                item["original_path"] = f'originals/{item["id"]}_{safe}'
                archive.writestr(item["original_path"], data)
                metadata.append(item)
            count = 0
            with archive.open("telemetry_samples.jsonl", "w") as stream:
                for row in db.execute("SELECT * FROM telemetry_samples ORDER BY upload_id,ordinal"):
                    item = dict(row)
                    item["raw"] = json.loads(item["raw"])
                    item["flags"] = json.loads(item["flags"])
                    stream.write((dumps(item) + "\n").encode("utf-8"))
                    count += 1
            archive.writestr("telemetry_uploads.json", dumps(metadata))
            archive.writestr("manifest.json", dumps({"schema_version": VERSION, "created": now(),
                "process_runs":len(reports),"uploads": len(metadata), "samples": count, "scope": SCOPE}))
            archive.writestr("README.txt", "本包为独立设备观测，包含待审、已提交和更正来源的全部归档。\n"
                "JSONL 按 upload_id、ordinal 保存原行序。observed_at 是解析时间，原时间值保留在 raw。\n"
                "缺测、非法数值、同秒冲突和时间倒序均保留，不能用排序或去重静默覆盖。\n"
                "supersedes 只记录新文件对旧文件的更正关系，旧件不会删除。\n"
                "产品履历与模型输出请另行导出产品采集包。四点数据不经产品配对与时间检查不能作为单台输入。\n")
        return output.getvalue()


def attach_telemetry(app, store, capture):
    telemetry = Telemetry(store, capture.origin)
    app.state.telemetry = telemetry

    def safe(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, TypeError, sqlite3.IntegrityError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/telemetry/schema")
    def schema():
        return {"version": VERSION, "channels": CHANNELS, "scope": SCOPE,
                "required_columns": ["observed_at", *CHANNELS], "aliases": ALIASES,
                "naive_timezone": "Asia/Shanghai", "max_rows": MAX_ROWS, "max_bytes": MAX_BYTES}

    @app.post("/api/telemetry/process")
    def save_process(report: str=Form(...), image: UploadFile=File(None)):
        data=safe(json.loads,report)
        if not isinstance(data,dict):raise HTTPException(422,'报告格式不正确')
        return safe(put_run,store,capture.origin,data,image.file.read(5*1024*1024+1) if image else b'')

    @app.get("/api/telemetry/process")
    def process_list(origin: str=''):
        return safe(runs,store,safe(capture.origin,origin))

    @app.get("/api/telemetry/process/{rid}/board")
    def board(rid:int):
        with store.db() as db:
            row=db.execute("SELECT image,mime,origin FROM process_runs WHERE id=?", (rid,)).fetchone()
        if not row or not row['image']:raise HTTPException(404,'无布点图')
        safe(capture.origin,row['origin'])
        return Response(row['image'],media_type=row['mime'])

    @app.get("/api/telemetry/uploads")
    def listing():
        return telemetry.listing()

    @app.post("/api/telemetry/upload")
    def upload(file: UploadFile = File(...), operator: str = Form(...), origin: str = Form("enterprise"),
               device_id: str = Form(""), line_id: str = Form(""), lane_id: str = Form(""),
               unit: str = Form(...), sensor_object: str = Form("unknown"), sheet: str = Form(""),
               layout_ref: str = Form(""), supersedes: str = Form("")):
        return safe(telemetry.upload, file.file.read(MAX_BYTES + 1), file.filename or "设备原文件", operator,
                    origin, device_id, line_id, lane_id, unit, sensor_object, sheet, layout_ref, supersedes)

    @app.get("/api/telemetry/upload/{uid}")
    def info(uid: int, page: int = Query(1, ge=1, le=6000)):
        return safe(telemetry.info, uid, page)

    @app.post("/api/telemetry/upload/{uid}/commit")
    def commit(uid: int):
        return safe(telemetry.commit, uid)

    @app.get("/api/telemetry/upload/{uid}/original")
    def original(uid: int):
        with store.db() as db:
            row = db.execute("SELECT name,content FROM telemetry_uploads WHERE id=?", (uid,)).fetchone()
        if not row:
            raise HTTPException(404, "设备原文件不存在")
        return Response(row["content"], media_type="application/octet-stream",
                        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(row['name'])}"})

    @app.get("/api/telemetry/export")
    def export():
        return Response(telemetry.export(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="meter-device-telemetry.zip"'})

    return telemetry
