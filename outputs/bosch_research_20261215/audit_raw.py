"""Read-only Bosch audit. Original workbooks and saved model outputs remain intact."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SRC = ROOT / 'archive/doc_scripts_and_scratch/.codex_analysis/GBH2-24_20260930_105717/GBH2-24'
OLD = ROOT / 'archive/experiments_history/thesis_experiments_20261026/bosch_mechanism_network'

def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def save_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def anonymous(value):
    return hashlib.sha256(('bosch-device-v1:' + value).encode()).hexdigest()[:24]

def finite(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None

def date(value):
    if isinstance(value, datetime):
        return value
    text = str(value or '').replace(' ASIA/SHANGHAI', '').split()
    if len(text) < 3:
        return None
    clock = text[1]
    if '.' in clock:
        clock, fraction = clock.rsplit('.', 1)
        clock += '.' + fraction[:6]
    try:
        return datetime.strptime(f'{text[0]} {clock} {text[2]}', '%d-%b-%y %I.%M.%S.%f %p')
    except ValueError:
        return None

def usable(r):
    v = r['value']
    if v is None or r['count'] != 1 or (v == 0 and r['state'] == '0'):
        return False
    return v >= 0 if r['param'].startswith('WP7Leakage') else v > 0

def main():
    workbook = SRC / 'MES 生产记录.xlsx'
    meta = json.loads((OLD / 'model_metadata.json').read_text(encoding='utf-8'))
    assert digest(workbook) == meta['source_sha256'], 'Raw source differs from historical model source'
    book = load_workbook(workbook, read_only=True, data_only=True, keep_links=False)
    sheet = book.worksheets[0]
    headers = list(next(sheet.iter_rows(max_row=1, values_only=True)))
    events = {}; params = defaultdict(list); counters = Counter(); schemas = defaultdict(Counter)
    stamp_differences = []
    unique_parts = defaultdict(set); serial_types = defaultdict(set); serial_events = defaultdict(list)
    for rn, row in enumerate(sheet.iter_rows(min_row=2, max_col=23, values_only=True), 2):
        if not any(v not in (None, '') for v in row):
            continue
        counters['parameter_rows'] += 1
        key = str(row[2]).strip(); serial = str(row[4]).strip(); name = str(row[7]).strip()
        t = date(row[6]); stamp = date(row[22])
        e = events.setdefault(key, {'serial': serial, 'product': str(row[0]) + ' | ' + str(row[1]),
            'date': t, 'records': {}, 'time_values': set()})
        assert e['serial'] == serial and e['product'] == str(row[0]) + ' | ' + str(row[1])
        if t is None:
            counters['invalid_result_timestamps'] += 1
        else:
            e['time_values'].add(t)
        old_count = e['records'].get(name, {}).get('count', 0)
        r = {'param': name, 'value': finite(row[10]), 'state': str(row[12]), 'unit': str(row[13]),
            'lower': finite(row[16]), 'upper': finite(row[17]), 'tolerance_type': str(row[15]),
            'set_value': str(row[18] or ''), 'count': old_count + 1, 'row': rn}
        e['records'][name] = r
        params[name].append(r)
        serial_types[serial].add(e['product'])
        unique_parts[str(row[3])].add(serial)
        schemas[name][(r['unit'], r['lower'], r['upper'], r['tolerance_type'])] += 1
        if finite(row[10]) is not None:
            counters['result_string_numeric'] += 1
        if finite(row[11]) is not None:
            counters['result_value_numeric'] += 1
        if stamp and t and stamp < t:
            counters['write_timestamp_before_result'] += 1
        if stamp and t:
            stamp_differences.append((stamp-t).total_seconds())
    book.close()
    for key, event in events.items():
        serial_events[event['serial']].append((key, event))
    first = {}; repeated = []; ambiguity = 0
    for serial, items in serial_events.items():
        good = sorted([(k, e) for k, e in items if e['date'] is not None], key=lambda x: (x[1]['date'], x[0]))
        if not good:
            continue
        first[serial] = good[0][1]
        if len(good) > 1:
            ambiguity += sum(e['date'] == good[0][1]['date'] for _, e in good) > 1
            changed = []
            for name in meta['fields']:
                values = [e['records'][name]['value'] for _, e in good if name in e['records']]
                if len(set(values)) > 1:
                    changed.append(name)
            repeated.append({'device_id': anonymous(serial), 'events': len(good),
                'first_date': str(good[0][1]['date']), 'last_date': str(good[-1][1]['date']),
                'elapsed_hours': (good[-1][1]['date']-good[0][1]['date']).total_seconds()/3600,
                'changed_channels': '|'.join(changed)})
    d = dict(np.load(OLD / 'data.npz', allow_pickle=False))
    fields = meta['fields']; N = len(d['serial']); P = len(fields)
    raw = np.full((N, P), np.nan); valid = np.zeros((N, P), dtype=bool)
    lower = np.full((N,P), np.nan); upper = lower.copy(); states = np.full((N,P), '',dtype='<U12')
    first_days = Counter(); first_products = Counter(); field_rows = []; date_rows = []; tolerance_rows = []
    for i, serial in enumerate(d['serial']):
        event = first[str(serial)]
        assert event['product'] == str(d['types'][i])
        assert str(event['date'].date()) == str(d['dates'][i])
        first_days[str(event['date'].date())] += 1; first_products[event['product']] += 1
        for j, name in enumerate(fields):
            r = event['records'].get(name)
            if r is None:
                continue
            raw[i,j] = r['value'] if r['value'] is not None else np.nan
            valid[i,j] = usable(r); states[i,j] = r['state']
            lower[i,j] = r['lower'] if r['lower'] is not None else np.nan
            upper[i,j] = r['upper'] if r['upper'] is not None else np.nan
    assert np.array_equal(valid, d['valid']), 'First-event validity differs from frozen model data'
    assert np.allclose(raw, d['raw'], equal_nan=True, rtol=1e-6, atol=1e-6)
    for name, rr in params.items():
        j = fields.index(name) if name in fields else None
        all_values = [r['value'] for r in rr if r['value'] is not None]
        cc = Counter(all_values); st = Counter(r['state'] for r in rr)
        row = {'parameter': name,'unit': '|'.join(sorted({r['unit'] for r in rr})),
            'all_event_rows':len(rr), 'numeric_rows':len(all_values), 'unique_numeric_values':len(cc),
            'most_common_value':cc.most_common(1)[0][0], 'most_common_share':cc.most_common(1)[0][1]/len(rr),
            'zero_rows':cc[0.0], 'state0_rows':st['0'],'state1_rows':st['1'],'state2_rows':st['2'],
            'first_devices_valid':int(valid[:,j].sum()) if j is not None else '',
            'schema_variants':len(schemas[name])}
        field_rows.append(row)
        for (unit, lo, hi, typ), n in schemas[name].items():
            tolerance_rows.append({'parameter':name,'unit':unit,'lower':lo,'upper':hi,'tolerance_type':typ,'rows':n})
    for day in sorted(first_days):
        sel = d['dates'] == day
        for j, name in enumerate(fields):
            m = sel & valid[:,j]; x = raw[m,j]
            date_rows.append({'date':day,'split':str(d['split'][np.flatnonzero(sel)[0]]),'parameter':name,
                'first_devices':int(sel.sum()),'valid_devices':int(m.sum()),
                'median':float(np.median(x)) if len(x) else '',
                'q05':float(np.quantile(x,.05)) if len(x) else '',
                'q95':float(np.quantile(x,.95)) if len(x) else '',
                'state0_devices':int((sel & (states[:,j]=='0')).sum()),
                'state2_devices':int((sel & (states[:,j]=='2')).sum())})
    # Source-configured range is recorded metadata, pending official program interpretation.
    range_rows = []
    for j,name in enumerate(fields):
        for state in sorted(set(states[:,j])):
            sel = valid[:,j] & (states[:,j] == state)
            both = sel & np.isfinite(lower[:,j]) & np.isfinite(upper[:,j])
            low = both & (raw[:,j] < lower[:,j]); high = both & (raw[:,j] > upper[:,j])
            range_rows.append({'parameter':name,'state':state,'usable_devices':int(sel.sum()),
                'with_both_numeric_limits':int(both.sum()),'below_source_lower':int(low.sum()),
                'above_source_upper':int(high.sum()),'inside_source_range':int((both & ~low & ~high).sum())})
    repair_file = SRC / 'GBH2-24 2026.08 维修记录.xlsx'
    book = load_workbook(repair_file, read_only=True, data_only=True, keep_links=False)
    sheet = book['所有生产日期']; records = defaultdict(list); parts = Counter(); orders = set(); repair_models = Counter()
    for rn,row in enumerate(sheet.iter_rows(min_row=2,max_col=13,values_only=True),2):
        if row[0] == 'Overall Result' or row[4] in (None,''):
            continue
        serial = str(row[4]).strip()
        r = {'month':str(row[8] or ''),'model':str(row[1] or ''),'part':str(row[6] or ''),'row':rn}
        records[serial].append(r); parts[r['part']] += 1; repair_models[r['model']] += 1
        orders.add(str(row[11] or ''))
    book.close()
    matched = []
    for serial in sorted(set(first) & set(records)):
        e = first[serial]; month = f'{e["date"].month:02}.{e["date"].year}'
        rr = records[serial]
        matched.append({'device_id':anonymous(serial),'mes_date':str(e['date'].date()),'mes_product':e['product'],
            'repair_model':'|'.join(sorted({r['model'] for r in rr})),
            'repair_month':'|'.join(sorted({r['month'] for r in rr})),
            'month_compatible':all(r['month'] == month for r in rr),
            'repair_detail_rows':len(rr),'parts':'|'.join(sorted({r['part'] for r in rr})),
            'identity_confirmed':False})
    summary = {'as_of':'2026-12-15','sources':{p.name:{'path':str(p),'sha256':digest(p)} for p in [workbook,repair_file]},
        'headers':headers,'counts':dict(counters),'events':len(events),'first_devices':len(first),
        'production_dates':len(first_days),'product_combinations':len(first_products),
        'repeated_devices':len(repeated),'extra_events':len(events)-len(first),'earliest_timestamp_ties':int(ambiguity),
        'serial_multiple_product_combinations':sum(len(v)>1 for v in serial_types.values()),
        'unique_part_ids_mapping_multiple_serials':sum(len(v)>1 for v in unique_parts.values()),
        'event_duplicate_parameter_records':sum(r['count']>1 for e in events.values() for r in e['records'].values()),
        'event_mixed_result_timestamps':sum(len(e['time_values'])>1 for e in events.values()),
        'first_by_date':dict(sorted(first_days.items())),'first_by_product':dict(first_products),
        'frozen_data_reconciliation':{'valid_masks_equal':True,'values_equal_float32_tolerance':True,
            'serials_dates_products_equal':True},
        'repair':{'details':sum(len(v) for v in records.values()),'serial_strings':len(records),'distinct_orders':len(orders),
            'exact_string_overlap':len(matched),'month_compatible':sum(r['month_compatible'] for r in matched),
            'month_conflicts':sum(not r['month_compatible'] for r in matched),
            'top_parts':parts.most_common(15),'models':dict(repair_models),'confirmed_identities':0}}
    save_json('raw_audit.json',summary)
    save_csv('field_quality.csv',field_rows);save_csv('source_range_schemas.csv',tolerance_rows)
    save_csv('first_by_date_and_channel.csv',date_rows);save_csv('state_vs_source_ranges.csv',range_rows)
    save_csv('repeated_measurements_anonymous.csv',repeated);save_csv('repair_links_anonymous.csv',matched)
    repeat_records = []
    for serial, items in serial_events.items():
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda x: (x[1]['date'], x[0]))
        for rank, (_, event) in enumerate(ordered):
            for name, record in event['records'].items():
                repeat_records.append({'device_id':anonymous(serial),'event_rank':rank,
                    'event_time':str(event['date']),'product':event['product'],'parameter':name,
                    'value':record['value'],'state':record['state'],'usable':usable(record)})
    save_csv('repeat_event_values_anonymous.csv',repeat_records)
    if stamp_differences:
        summary['timestamp_difference_seconds'] = dict(zip(
            ['min','q01','median','q99','max'],np.quantile(stamp_differences,[0,.01,.5,.99,1]).tolist()))
    summary['timestamp_note'] = 'Result and write timestamps need program semantics before temporal availability can be certified.'
    save_json('raw_audit.json',summary)
    np.savez_compressed(OUT / 'source_ranges_anonymous.npz',lower=lower,upper=upper,states=states,
        device_id=np.array([anonymous(str(s)) for s in d['serial']]))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['headers','first_by_product','sources']},ensure_ascii=False,indent=2),flush=True)

if __name__ == '__main__':
    main()
