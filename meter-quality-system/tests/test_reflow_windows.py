from datetime import datetime, timedelta
import csv
import io
import json

import pytest

from remf_app.telemetry import parse_rows
from remf_app.reflow_windows import build_windows, export_windows


def source(days=10, n=110):
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(['SJ', '测试点1', '测试点2', '测试点3', '测试点4'])
    for d in range(days):
        for i in range(n):
            w.writerow([(datetime(2026, 11, 1)+timedelta(days=d, seconds=12*i)).isoformat(), 150+i/100, 170, 238, 45])
    return f.getvalue().encode('utf-8')


def test_dates_are_assigned_before_nonoverlapping_windowing():
    windows, manifest = build_windows(parse_rows(source(), 'x.csv'))
    assert manifest['split_windows'] == {'train': 14, 'validation': 2, 'test': 4}
    assert manifest['window_rows'] == 1000
    assert sum(manifest['unused_tail_rows'].values()) == 100
    assert len({r['ordinal'] for w in windows for r in w['rows']}) == 1000
    assert max(w['date'] for w in windows if w['split'] == 'train') < min(w['date'] for w in windows if w['split'] == 'validation')
    assert max(w['date'] for w in windows if w['split'] == 'validation') < min(w['date'] for w in windows if w['split'] == 'test')
    assert all(w['duration_seconds'] == 588 for w in windows)


def test_conflict_or_missing_excludes_whole_date():
    rows = parse_rows(source(), 'x.csv')
    rows[0]['values'][0] = None
    rows[110]['observed_at'] = rows[111]['observed_at']
    windows, manifest = build_windows(rows)
    assert len(manifest['excluded_dates']) == 2
    assert not any(w['date'] in ('2026-11-01', '2026-11-02') for w in windows)
    assert 'duplicate_timestamp' in manifest['excluded_dates']['2026-11-02']


def test_irregular_interval_starts_a_new_run():
    rows = parse_rows(source(days=3, n=110), 'x.csv')
    for row in rows[40:110]:
        row['observed_at'] = (datetime.fromisoformat(row['observed_at'])+timedelta(seconds=30)).isoformat()
    windows, manifest = build_windows(rows)
    day = [w for w in windows if w['date'] == '2026-11-01']
    assert len(day) == 1
    assert day[0]['rows'][0]['ordinal'] == 41
    assert day[0]['rows'][-1]['ordinal'] == 90


def test_export_is_auditable_and_does_not_assign_product_labels(tmp_path):
    src = tmp_path/'x.csv'
    src.write_bytes(source())
    out = tmp_path/'result'
    m = export_windows(src, out)
    assert m['unit'] == 'unverified'
    assert m['root_cause_labels'] is None
    assert m['product_link'] is None
    assert m['ten_zone_mapping'] is None
    first = json.loads((out/'sequences.jsonl').read_text().splitlines()[0])
    assert len(first['lineage']) == 50
    assert len(first['values']) == 50
    assert first['lineage'][0]['source_row'] == 2
    assert first['source_sha256'] == m['source_sha256']
    with pytest.raises(ValueError, match='为空'):
        export_windows(src, out)


def test_reject_too_few_dates_and_invalid_window():
    with pytest.raises(ValueError, match='三个'):
        build_windows(parse_rows(source(days=2), 'x.csv'))
    with pytest.raises(ValueError):
        build_windows(parse_rows(source(), 'x.csv'), length=1)
