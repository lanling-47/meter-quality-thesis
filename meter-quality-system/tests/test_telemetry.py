"""Lossless device intake stays separate from the product/model pipelines."""
import csv
import hashlib
import io
import json
import sqlite3
import zipfile

import pytest
from fastapi.testclient import TestClient
from remf_app.web import create_app
from remf_app.telemetry import audit_rows, parse_rows


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("REMF_DESKTOP_MODE", "enterprise")
    with TestClient(create_app(state=tmp_path, seed=False, load_model=False)) as result:
        yield result


def file_bytes(rows, header=("row", "测试点1", "测试点2", "测试点3", "测试点4", "SJ", "企业备注")):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def upload(client, data, **extra):
    return client.post("/api/telemetry/upload", files={"file": ("设备温度.csv", data)},
                       data={"operator": "测试工程师", "origin": "enterprise", "unit": "unverified", **extra})


def simple():
    return file_bytes([[1, 150, 170, 238, 45, "2026-11-01 08:00:00", "原始值"],
                       [2, 150.2, 170, 238, 45, "2026-11-01 08:00:12", "=原样保留"]])


def test_unpaired_upload_does_not_create_product_or_model_input(client):
    response = upload(client, simple())
    assert response.status_code == 200, response.text
    item = response.json()
    assert item["audit"]["rows"] == 2
    assert item["metadata"]["product_link"] == "unpaired"
    assert item["metadata"]["model_mapping"] == "none"
    assert item["metadata"]["unit"] == "unverified"
    assert "device_id" in item["audit"]["unverified_metadata"]
    assert item["preview"][1]["raw"]["企业备注"] == "=原样保留"
    assert client.post(f'/api/telemetry/upload/{item["id"]}/commit').json()["committed"]
    assert client.get("/api/capture/products").json()["total"] == 0
    with client.app.state.store.db() as db:
        for table in ("records", "capture_events", "capture_predictions", "scenarios"):
            assert db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0] == 0


def test_source_order_conflict_and_missing_are_preserved(client):
    raw = file_bytes([[1, 150, 170, 238, 45, "2026-11-01 08:00:12", ""],
                      [2, 150, 170, 236, 45, "2026-11-01 08:00:00", ""],
                      [3, "", 170, 239, 45, "2026-11-01 08:00:12", ""]])
    item = upload(client, raw).json()
    audit = item["audit"]
    assert audit["source_time_backwards"] == 1
    assert audit["conflicting_time_groups"] == 1
    assert audit["duplicate_time_rows"] == 2
    assert audit["missing_any_rows"] == 1
    assert [row["raw"]["row"] for row in item["preview"]] == ["1", "2", "3"]
    assert item["preview"][2]["point_1"] is None
    assert "missing_point_1" in item["preview"][2]["flags"]
    assert item["sha256"] == hashlib.sha256(raw).hexdigest()
    assert client.get(f'/api/telemetry/upload/{item["id"]}/original').content == raw


def test_identical_file_and_metadata_are_idempotent(client):
    first = upload(client, simple(), device_id="F01").json()
    second = upload(client, simple(), device_id="F01").json()
    assert first["id"] == second["id"]
    assert client.get("/api/telemetry/uploads").json()["total"] == 1
    assert client.post(f'/api/telemetry/upload/{first["id"]}/commit').json()["committed"]
    assert not client.post(f'/api/telemetry/upload/{first["id"]}/commit').json()["committed"]
    with client.app.state.store.db() as db:
        assert db.execute("SELECT COUNT(*) FROM telemetry_samples").fetchone()[0] == 2


def test_same_file_different_device_requires_separate_explicit_metadata(client):
    one = upload(client, simple(), device_id="F01").json()
    two = upload(client, simple(), device_id="F02").json()
    assert one["id"] != two["id"]
    assert one["sha256"] == two["sha256"]
    assert one["metadata"]["device_id"] == "F01"
    assert two["metadata"]["device_id"] == "F02"


def test_invalid_file_is_archived_and_cannot_commit(client):
    raw = b"wrong,header\n1,2\n"
    item = upload(client, raw).json()
    assert item["status"] == "needs_review"
    assert "error" in item["audit"]
    assert client.post(f'/api/telemetry/upload/{item["id"]}/commit').status_code == 422
    assert client.get(f'/api/telemetry/upload/{item["id"]}/original').content == raw


@pytest.mark.parametrize("bad", ["NaN", "inf", "=2+2", "not-a-number"])
def test_invalid_numeric_stays_raw_without_nan_or_imputation(client, bad):
    item = upload(client, file_bytes([[1, bad, 170, 238, 45, "2026-11-01 08:00:00", ""]])).json()
    assert item["preview"][0]["point_1"] is None
    assert item["preview"][0]["raw"]["测试点1"] == bad
    assert "invalid_point_1" in item["preview"][0]["flags"]
    assert item["audit"]["channels"]["point_1"]["invalid_count"] == 1


def test_invalid_time_is_retained(client):
    item = upload(client, file_bytes([[1, 150, 170, 238, 45, "bad", ""]])).json()
    assert item["preview"][0]["observed_at"] is None
    assert item["audit"]["invalid_time_rows"] == 1
    assert item["preview"][0]["raw"]["SJ"] == "bad"


def test_timezone_is_normalized_with_explicit_assumption(client):
    raw = file_bytes([[1, 150, 170, 238, 45, "2026-11-01T00:00:00Z", ""],
                      [2, 150, 170, 238, 45, "2026-11-01 08:00:00", ""]])
    item = upload(client, raw).json()
    assert item["preview"][0]["observed_at"] == item["preview"][1]["observed_at"]
    assert "timezone_assumed_Asia_Shanghai" not in item["preview"][0]["flags"]
    assert "timezone_assumed_Asia_Shanghai" in item["preview"][1]["flags"]
    assert item["audit"]["duplicate_time_groups"] == 1
    assert item["audit"]["conflicting_time_groups"] == 0


def test_export_contains_original_and_all_rows_in_source_order(client):
    raw = simple()
    item = upload(client, raw).json()
    with zipfile.ZipFile(io.BytesIO(client.get("/api/telemetry/export").content)) as archive:
        meta = json.loads(archive.read("telemetry_uploads.json"))
        rows = [json.loads(line) for line in archive.read("telemetry_samples.jsonl").decode().splitlines()]
        manifest = json.loads(archive.read("manifest.json"))
        assert archive.read(meta[0]["original_path"]) == raw
        assert meta[0]["sha256"] == hashlib.sha256(raw).hexdigest()
        assert [r["ordinal"] for r in rows] == [1, 2]
        assert manifest["samples"] == 2
        assert rows[1]["raw"]["企业备注"] == "=原样保留"


def test_correction_is_new_file_link_and_old_file_remains(client):
    old = upload(client, simple()).json()
    raw = file_bytes([[1, 151, 170, 238, 45, "2026-11-01 08:00:00", "更正"]])
    new = upload(client, raw, supersedes=str(old["id"])).json()
    assert new["supersedes"] == old["id"]
    assert client.get(f'/api/telemetry/upload/{old["id"]}/original').content == simple()
    assert upload(client, raw, supersedes="99999").status_code == 422


def test_enterprise_mode_rejects_synthetic_origin(client):
    assert upload(client, simple(), origin="synthetic").status_code == 422


def test_required_unit_and_operator_are_checked(client):
    assert upload(client, simple(), unit="K").status_code == 422
    assert upload(client, simple(), operator="").status_code == 422


def test_xlsx_preserves_formulas_and_datetimes(client):
    from datetime import datetime
    from openpyxl import Workbook
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "SQL Results"
    worksheet.append(["row", "测试点1", "测试点2", "测试点3", "测试点4", "SJ"])
    worksheet.append([1, "=150+1", 170, 238, 45, datetime(2026, 11, 1, 8)])
    stream = io.BytesIO()
    workbook.save(stream)
    response = client.post("/api/telemetry/upload", files={"file": ("原温度.xlsx", stream.getvalue())},
                           data={"operator": "测试", "unit": "degC"})
    item = response.json()
    assert item["audit"]["rows"] == 1
    assert item["preview"][0]["raw"]["测试点1"] == "=150+1"
    assert item["preview"][0]["point_1"] is None


def test_schema_aliases_duplicate_and_ambiguous_headers(client):
    schema = client.get("/api/telemetry/schema").json()
    assert schema["aliases"]["SJ"] == "observed_at"
    data = file_bytes([[150, 170, 238, 45, "x", "x"]],
                      header=["point_1", "point_2", "point_3", "point_4", "SJ", "observed_at"])
    assert upload(client, data).json()["status"] == "needs_review"


def test_equipment_unnamed_row_number_column_is_preserved(client):
    raw = file_bytes([[17, 150, 170, 238, 45, "2026-11-01 08:00:00"]],
                     header=["", "测试点1", "测试点2", "测试点3", "测试点4", "SJ"])
    item = upload(client, raw).json()
    assert item['status'] == 'staged'
    assert item['preview'][0]['raw']['__unnamed_column_1'] == '17'
    assert 'unnamed_header_column_1' in item['preview'][0]['flags']
    assert client.get(f'/api/telemetry/upload/{item["id"]}/original').content == raw


def test_pagination_and_restart_use_saved_data(tmp_path, monkeypatch):
    monkeypatch.setenv("REMF_DESKTOP_MODE", "enterprise")
    raw = file_bytes([[i, 150, 170, 238, 45, "2026-11-01 08:00:00", ""] for i in range(65)])
    with TestClient(create_app(state=tmp_path, seed=False, load_model=False)) as client:
        item = upload(client, raw).json()
    with TestClient(create_app(state=tmp_path, seed=False, load_model=False)) as client:
        page = client.get(f'/api/telemetry/upload/{item["id"]}?page=2').json()
        assert len(page["preview"]) == 15
        assert page["preview"][0]["ordinal"] == 51
        assert client.get(f'/api/telemetry/upload/{item["id"]}?page=0').status_code == 422


def test_new_tables_can_be_added_to_existing_store(tmp_path, monkeypatch):
    monkeypatch.setenv("REMF_DESKTOP_MODE", "enterprise")
    tmp_path.mkdir(exist_ok=True)
    with sqlite3.connect(tmp_path / "workbench.sqlite3") as db:
        db.execute("CREATE TABLE preserved_legacy(id TEXT)")
        db.execute("INSERT INTO preserved_legacy VALUES('keep')")
    with TestClient(create_app(state=tmp_path, seed=False, load_model=False)) as client:
        assert upload(client, simple()).status_code == 200
        with client.app.state.store.db() as db:
            assert db.execute("SELECT id FROM preserved_legacy").fetchone()[0] == "keep"
