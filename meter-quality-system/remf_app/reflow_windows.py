"""Date-isolated, nonoverlapping windows of unpaired four-point telemetry.

This module creates equipment-observation sequences, never product/root-cause
labels or ten-zone features. It preserves exact source-row lineage.
"""
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .telemetry import CHANNELS, VERSION, audit_rows, parse_rows

WINDOW_VERSION = 'reflow-four-point-windows-1.0.0'


def build_windows(rows, length=50, interval_min=10., interval_max=18.):
    if length < 2 or interval_min <= 0 or interval_max < interval_min:
        raise ValueError('窗口长度或采样间隔无效')
    # Operate on independent copies because audit_rows attaches quality flags.
    rows = [{**r, 'flags': list(r['flags'])} for r in rows]
    audit = audit_rows(rows)
    days = defaultdict(list)
    invalid_time = []
    for row in rows:
        if row['observed_at'] is None:
            invalid_time.append(row)
        else:
            days[row['observed_at'][:10]].append(row)
    bad_days = {}
    clean = {}
    for day, group in sorted(days.items()):
        reasons = set()
        if any(any(v is None for v in row['values']) for row in group):
            reasons.add('missing_or_invalid_channel')
        if any(any(f in ('conflicting_timestamp', 'repeated_timestamp') for f in row['flags']) for row in group):
            reasons.add('duplicate_timestamp')
        if reasons:
            bad_days[day] = sorted(reasons)
        else:
            clean[day] = sorted(group, key=lambda r: (r['observed_at'], r['ordinal']))
    dates = sorted(clean)
    if len(dates) < 3:
        raise ValueError('至少需要三个无缺失及时间冲突的独立日期用于时间划分')
    ntrain = max(1, int(len(dates) * .7))
    nval = max(1, int(len(dates) * .15))
    if ntrain + nval >= len(dates):
        ntrain = len(dates) - 2
        nval = 1
    date_splits = {day: ('train' if i < ntrain else 'validation' if i < ntrain + nval else 'test')
                   for i, day in enumerate(dates)}
    windows = []
    unused = Counter()
    for day, group in clean.items():
        runs = [[]]
        previous = None
        for row in group:
            t = datetime.fromisoformat(row['observed_at'])
            if previous is not None and not interval_min <= (t - previous).total_seconds() <= interval_max:
                runs.append([])
            runs[-1].append(row)
            previous = t
        for run in runs:
            for start in range(0, len(run), length):
                block = run[start:start + length]
                if len(block) != length:
                    unused[date_splits[day]] += len(block)
                    continue
                intervals = [(datetime.fromisoformat(b['observed_at']) - datetime.fromisoformat(a['observed_at'])).total_seconds()
                             for a, b in zip(block, block[1:])]
                windows.append({'window_id': f'RF4-{len(windows)+1:07d}', 'date': day,
                                'split': date_splits[day], 'rows': block,
                                'start': block[0]['observed_at'], 'end': block[-1]['observed_at'],
                                'duration_seconds': (datetime.fromisoformat(block[-1]['observed_at']) - datetime.fromisoformat(block[0]['observed_at'])).total_seconds(),
                                'median_interval_seconds': statistics.median(intervals)})
    counts = Counter(w['split'] for w in windows)
    # Explicit guards against overlap and date leakage.
    used = [r['ordinal'] for w in windows for r in w['rows']]
    assert len(used) == len(set(used))
    assert all(len({date_splits[w['date']] for w in windows if w['date'] == day}) <= 1 for day in dates)
    manifest = {'version': WINDOW_VERSION, 'parser_version': VERSION,
                'scope': 'unpaired_equipment_observation_only', 'product_link': None,
                'root_cause_labels': None, 'ten_zone_mapping': None,
                'policy': 'Exclude a whole date if any channel is invalid or any timestamp repeats; then sort within date. Split dates chronologically before windowing. No interpolation. No overlapping windows.',
                'window_length': length, 'interval_seconds': [interval_min, interval_max],
                'source_audit': audit, 'clean_date_count': len(dates),
                'clean_rows': sum(map(len, clean.values())), 'date_splits': date_splits,
                'excluded_dates': bad_days, 'invalid_time_rows': len(invalid_time),
                'windows': len(windows), 'window_rows': len(used),
                'split_windows': dict(counts), 'unused_tail_rows': dict(unused),
                'date_overlap': False, 'row_overlap': False}
    return windows, manifest


def export_windows(source, output, device_id='', unit='unverified', sensor_object='unknown', length=50):
    source, output = Path(source), Path(output)
    if unit not in ('degC', 'unverified'):
        raise ValueError('单位只能为 degC 或 unverified')
    if output.exists() and any(output.iterdir()):
        raise ValueError('输出文件夹须为空，以免覆盖既有实验版本')
    data = source.read_bytes()
    rows = parse_rows(data, source.name)
    windows, manifest = build_windows(rows, length=length)
    output.mkdir(parents=True, exist_ok=True)
    manifest.update(source_name=source.name, source_sha256=hashlib.sha256(data).hexdigest(),
                    device_id=device_id or None, unit=unit, sensor_object=sensor_object,
                    missing_metadata=[k for k, v in [('device_id', device_id), ('unit', unit != 'unverified'),
                                                   ('sensor_object', sensor_object != 'unknown')] if not v])
    with (output/'windows.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['window_id', 'split', 'date', 'start', 'end', 'duration_seconds', 'median_interval_seconds', 'source_rows'])
        writer.writeheader()
        for window in windows:
            row = {k: window[k] for k in writer.fieldnames if k != 'source_rows'}
            row['source_rows'] = json.dumps([r['source_row'] for r in window['rows']])
            writer.writerow(row)
    with (output/'sequences.jsonl').open('w', encoding='utf-8') as f:
        for window in windows:
            row = {k: v for k, v in window.items() if k != 'rows'}
            row['source_sha256'] = manifest['source_sha256']
            row['channels'] = list(CHANNELS)
            row['observed_at'] = [r['observed_at'] for r in window['rows']]
            row['values'] = [r['values'] for r in window['rows']]
            row['lineage'] = [{'sheet': r['sheet'], 'source_row': r['source_row'], 'ordinal': r['ordinal']} for r in window['rows']]
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    manifest['outputs_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return manifest
