"""Preserve equipment feedback and construct date-isolated reference windows.

Source values never become PCB thermocouple temperatures. Product matching in
the companion generator is explicitly a simulated scenario.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl

ZONE = timezone(timedelta(hours=8))
CHANNELS = ['point_1', 'point_2', 'point_3', 'point_4']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_feedback(path):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=False, keep_links=False)
    sheet = workbook['SQL Results']
    iterator = sheet.iter_rows(values_only=True)
    header = list(next(iterator))
    if header[1:] != ['测试点1', '测试点2', '测试点3', '测试点4', 'SJ']:
        raise ValueError(f'Unrecognized source columns: {header}')
    rows = []
    try:
        for source_row, values in enumerate(iterator, 2):
            if all(x is None for x in values):
                continue
            values = list(values)
            stamp = values[5]
            if not isinstance(stamp, datetime):
                raise ValueError(f'Non-datetime SJ at source row {source_row}')
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=ZONE)
            numbers = []
            for x in values[1:5]:
                try:
                    value = float(x)
                    numbers.append(value if np.isfinite(value) else None)
                except (ValueError, TypeError):
                    numbers.append(None)
            rows.append(dict(source_row=source_row, source_ordinal=values[0],
                             timestamp=stamp.isoformat(), values=numbers))
    finally:
        workbook.close()
    return rows, header


def build_feedback(source, output, protocol, layout_source=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, header = read_feedback(source)
    days, times = defaultdict(list), defaultdict(list)
    backwards = 0
    previous = None
    for row in rows:
        stamp = row['timestamp']
        backwards += int(previous is not None and stamp < previous)
        previous = stamp
        days[stamp[:10]].append(row)
        times[stamp].append(row)
    duplicate_times = {t for t, group in times.items() if len(group) > 1}
    bad_days = {}
    for date, group in days.items():
        reasons = []
        if any(any(v is None for v in row['values']) for row in group):
            reasons.append('missing_or_invalid_feedback')
        if any(row['timestamp'] in duplicate_times for row in group):
            reasons.append('ambiguous_timestamp')
        if reasons:
            bad_days[date] = reasons
    clean_dates = sorted(set(days) - set(bad_days))
    if len(clean_dates) < 3:
        raise ValueError('Insufficient unambiguous dates')
    nt = max(1, int(len(clean_dates) * protocol['date_split'][0]))
    nv = max(1, int(len(clean_dates) * protocol['date_split'][1]))
    split_by_date = {date: 'train' if i < nt else 'validation' if i < nt + nv else 'test'
                     for i, date in enumerate(clean_dates)}
    windows, tails = [], Counter()
    size = protocol['window_length']
    low, high = protocol['interval_seconds']
    for date in clean_dates:
        ordered = sorted(days[date], key=lambda row: row['timestamp'])
        runs = [[]]
        previous = None
        for row in ordered:
            stamp = datetime.fromisoformat(row['timestamp'])
            if previous is not None and not low <= (stamp - previous).total_seconds() <= high:
                runs.append([])
            runs[-1].append(row)
            previous = stamp
        for run in runs:
            for start in range(0, len(run), size):
                block = run[start:start + size]
                if len(block) != size:
                    tails[split_by_date[date]] += len(block)
                    continue
                windows.append(dict(window_id=f'RF7-{len(windows) + 1:06d}', date=date,
                                    split=split_by_date[date], rows=block))
    train_values = np.array([r['values'] for date in clean_dates if split_by_date[date] == 'train'
                             for r in days[date]], dtype=float)
    medians = np.median(train_values, axis=0)
    source_hash = sha256(source)
    with (output / 'feedback_windows.jsonl').open('w', encoding='utf-8') as f:
        for w in windows:
            f.write(json.dumps(w, ensure_ascii=False, separators=(',', ':')) + '\n')
    ordered = sorted(rows, key=lambda r: r['timestamp'])
    intervals = [(datetime.fromisoformat(b['timestamp']) - datetime.fromisoformat(a['timestamp'])).total_seconds()
                 for a, b in zip(ordered, ordered[1:])]
    matrix = np.array([[np.nan if v is None else v for v in row['values']] for row in rows])
    stats = []
    for i, channel in enumerate(CHANNELS):
        x = matrix[:, i]
        stats.append(dict(channel=channel, count=int(np.isfinite(x).sum()), missing=int(np.isnan(x).sum()),
                          minimum=float(np.nanmin(x)), median=float(np.nanmedian(x)),
                          maximum=float(np.nanmax(x)), p05=float(np.nanquantile(x, .05)),
                          p95=float(np.nanquantile(x, .95))))
    manifest = dict(version=protocol['version'], source_name=Path(source).name, source_sha256=source_hash,
                    worksheet='SQL Results', source_range=f'A1:F{len(rows) + 1}', header=header,
                    rows=len(rows), dates=len(days), backwards_in_source_order=backwards,
                    duplicate_timestamp_groups=len(duplicate_times),
                    conflicting_timestamp_groups=sum(len({tuple(r['values']) for r in times[t]}) > 1 for t in duplicate_times),
                    duplicate_timestamp_rows=sum(len(times[t]) for t in duplicate_times),
                    missing_any_rows=int(np.isnan(matrix).any(axis=1).sum()),
                    median_sorted_interval_seconds=float(np.median(intervals)),
                    start=ordered[0]['timestamp'], end=ordered[-1]['timestamp'], channel_statistics=stats,
                    sensor_object=protocol['sensor_object'], sensor_object_evidence=protocol['sensor_object_evidence'],
                    unit=protocol['temperature_unit'], clean_dates=len(clean_dates), excluded_dates=bad_days,
                    split_by_date=split_by_date, windows=len(windows),
                    windows_by_split=dict(Counter(w['split'] for w in windows)), unused_tail_rows=dict(tails),
                    training_reference_medians=medians.tolist(), product_link='none_in_source',
                    root_cause_labels=None, ten_zone_mapping=None,
                    layout=dict(protocol['layout']),
                    layout_sha256=sha256(layout_source) if layout_source else None,
                    policy='Exclude a whole date if any timestamp conflicts or any feedback value is missing. No interpolation, no overlapping windows, date split before window construction.',
                    windows_sha256=sha256(output / 'feedback_windows.jsonl'))
    used_rows = [row['source_row'] for w in windows for row in w['rows']]
    assert len(used_rows) == len(set(used_rows))
    write_json(output / 'feedback_manifest.json', manifest)
    return windows, manifest


def aligned_feedback(window, entry_offset, protocol):
    """Causal as-of lookup along assumed transport, with exact source lineage."""
    p = protocol['virtual_transport']
    speed = p['speed_cm_min'] * 10 / 60
    positions = np.array(protocol['layout']['point_positions_from_left_mm'], float)
    t = np.array([(datetime.fromisoformat(row['timestamp']) - datetime.fromisoformat(window['rows'][0]['timestamp'])).total_seconds()
                  for row in window['rows']])
    v = np.array([row['values'] for row in window['rows']], float)
    arrival = entry_offset + positions / speed
    features, lineage = {}, []
    for k, target in enumerate(arrival):
        i = int(np.searchsorted(t + p['logging_delay_seconds'], target, side='right') - 1)
        if i < 0 or target - t[i] > p['maximum_matching_lag_seconds']:
            raise ValueError('No unambiguous causal feedback match')
        selected = (t <= t[i]) & (t >= t[i] - p['trailing_seconds'])
        if selected.sum() < 3:
            raise ValueError('Insufficient trailing feedback context')
        times, values = t[selected], v[selected, k]
        slope = float(np.polyfit(times - times[0], values, 1)[0])
        features[f'reflow_point_{k + 1}_feedback_reference'] = float(v[i, k])
        features[f'reflow_point_{k + 1}_trailing_std'] = float(np.std(values))
        features[f'reflow_point_{k + 1}_trailing_slope_per_s'] = slope
        lineage.append(dict(point=k + 1, source_row=window['rows'][i]['source_row'],
                            source_timestamp=window['rows'][i]['timestamp'],
                            expected_arrival_offset_seconds=float(target), matching_lag_seconds=float(target - t[i]),
                            trailing_source_rows=[window['rows'][j]['source_row'] for j in np.flatnonzero(selected)]))
    exit_offset = entry_offset + protocol['layout']['length_mm'] / speed
    if exit_offset + p['snapshot_delay_after_exit_seconds'] > t[-1]:
        raise ValueError('Scenario extends past the source window')
    return features, lineage, float(exit_offset)
