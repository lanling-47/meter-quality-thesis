"""Current-state views. No correction, model output or retest changes a first reading."""
from collections import defaultdict
import json
from .schema import OBS, LABELS, inspect_values

DOMAINS = {'计量': OBS[:10], '通信': OBS[10:11], '显示': OBS[11:]}
LIMITS = {c['key']: c for c in inspect_values(dict.fromkeys(OBS, 0))['checks']}


def summarize_inspection(items):
    """Merge parts of ONE run. Only timestamped valid measurements enter rates."""
    values = {}
    protocols = {p.get('protocol_version', '') for p in items}
    protocol = next(iter(protocols)) if len(protocols) == 1 else ''
    incompatible = set()
    outcomes = set()
    for p in items:
        if p['factory_result'] != 'UNKNOWN':
            outcomes.add(p['factory_result'])
        for k, item in p['values'].items():
            if k in ('comm_trials', 'lcd_expected_segments'):
                try:
                    matches = float(item['raw_value']) == (200 if k == 'comm_trials' else 42)
                except (TypeError, ValueError):
                    matches = False
                if not matches:
                    incompatible.add('通信' if k == 'comm_trials' else '显示')
            if k in OBS and p.get('occurred_at') and item.get('normalized') is not None \
                    and item.get('validity') == 'valid' and item.get('granularity') == 'unit':
                values[k] = item['normalized']
    status = {}
    for domain, keys in DOMAINS.items():
        if protocol != 'V7.3' or domain in incompatible or not all(k in values for k in keys):
            status[domain] = None
        else:
            status[domain] = any(abs(values[k]) > LIMITS[k]['limit'] for k in keys)
    return dict(inspection_id=items[0]['inspection_id'] if items else '',
                time=max((p.get('occurred_at', '') for p in items), default=''),
                protocol=protocol, values=values, domains=status, incompatible=sorted(incompatible),
                outcome=next(iter(outcomes)) if len(outcomes) == 1 else 'UNKNOWN')


def workflow(events, predictions):
    runs = defaultdict(list)
    timeline = []
    for e in events:
        if not e.get('active', True):
            continue
        p = e['payload']
        if e['kind'] in ('first_inspection', 'retest'):
            runs[(e['kind'], p['inspection_id'])].append(p)
        if e['kind'] in ('repair', 'confirmation', 'closure', 'first_inspection', 'retest'):
            timeline.append((e['kind'], p))
    first = summarize_inspection([p for kind, p in timeline if kind == 'first_inspection'])
    retests = [summarize_inspection(rows) for (kind, _), rows in runs.items() if kind == 'retest']
    retests.sort(key=lambda r: r['time'], reverse=True)
    last = timeline[-1][0] if timeline else ''
    diagnoses = [p for p in predictions if p['task'] == 'diagnosis']
    # A change to an input/mapping after inference invalidates the current review flag.
    latest = diagnoses[0] if diagnoses else None
    stale = bool(latest and latest.get('stale'))
    review = latest['output']['result'].get('review_baseline') if latest and not stale else None
    disagreement = bool(review and review.get('top1_disagreement'))
    abnormal = first['outcome']=='FAIL' or any(first['domains'].values())
    if last == 'closure':
        stage = '已结案'
    elif last == 'confirmation':
        stage = '待结案核对'
    elif last == 'repair':
        stage = '待复测'
    elif last == 'retest':
        stage = '待核查结论'
    elif not first['inspection_id']:
        stage = '待首检'
    elif abnormal or disagreement:
        stage = '待人工复核'
    elif first['outcome']=='PASS':
        stage = '已登记通过'
    else:
        stage = '待补录 / 判定'
    return dict(first=first, retests=retests, stage=stage, disagreement=disagreement,
                stale=stale, abnormal=abnormal, review_id=latest['id'] if latest else None)


def capture_data(db, origin):
    events = defaultdict(list)
    revisions = {}
    for e in db.execute('''SELECT e.id,e.kind,e.sample_id,e.payload FROM capture_events e
          JOIN capture_products p ON p.id=e.sample_id
          WHERE p.origin=? AND NOT EXISTS (SELECT 1 FROM capture_events newer WHERE newer.supersedes=e.id)
          ORDER BY e.id''', (origin,)):
        sid = e['sample_id']
        if e['kind'] in ('first_inspection','manufacturing','mapping','profile'):
            revisions[sid] = e['id']
        if e['kind'] not in ('manufacturing','mapping','profile'):
            events[sid].append({'kind':e['kind'], 'payload':json.loads(e['payload'])})
    outputs = {}
    for row in db.execute('''SELECT * FROM capture_predictions WHERE id IN
        (SELECT MAX(id) FROM capture_predictions WHERE task='diagnosis' GROUP BY sample_id)'''):
        sid = row['sample_id']
        cutoff = json.loads(row['input_snapshot']).get('input_event_id', -1)
        outputs[sid] = [dict(task='diagnosis',id=row['id'],output=json.loads(row['output']),
                             stale=revisions.get(sid,0)>cutoff)]
    for r in db.execute('SELECT * FROM capture_products WHERE origin=? ORDER BY updated DESC,id', (origin,)):
        sid = r['id']
        w = workflow(events[sid], outputs.get(sid, []))
        profile = json.loads(r['payload'])
        yield sid, profile.get('batch_id',''), w


def demo_data(db, origin):
    for r in db.execute('SELECT id,batch,failed,domains,result FROM records WHERE origin=? ORDER BY id', (origin,)):
        domains = json.loads(r['domains'])
        result = json.loads(r['result']) if r['result'] else {}
        disagreement = bool((result.get('review_baseline') or {}).get('top1_disagreement'))
        tested = r['failed'] != -1
        first = dict(inspection_id=r['id'] if tested else '', protocol='V7.3' if tested else '',
                     domains={d:(d in domains if tested else None) for d in DOMAINS})
        yield r['id'], r['batch'], dict(first=first, disagreement=disagreement, abnormal=r['failed']==1,
              stage='待首检' if not tested else '待人工复核' if r['failed'] else '未触发异常')


def quality_summary(store, source, origin, batch='', filter_by='priority', page=1):
    if source not in ('capture','records') or origin not in ('enterprise','synthetic'):
        raise ValueError('未知数据范围')
    groups = {}
    queue = []
    counts = dict(total=0, inspected=0, pending=0, abnormal=0, disagreement=0, closed=0)
    with store.db() as db:
        db.execute('BEGIN')
        for sid, bid, w in (capture_data if source=='capture' else demo_data)(db, origin):
            if batch and bid != batch:
                continue
            f = w['first']
            key = (bid, f['protocol'])
            g = groups.setdefault(key,dict(batch=bid,protocol=f['protocol'],total=0,
                domains={d:{'valid':0,'failed':0} for d in DOMAINS}))
            g['total'] += 1
            for domain, failed in f['domains'].items():
                if failed is not None:
                    g['domains'][domain]['valid'] += 1
                    g['domains'][domain]['failed'] += int(failed)
            closed = w['stage']=='已结案'
            conflict = w['disagreement'] and not closed
            pending = not f['inspection_id']
            counts['total'] += 1
            counts['inspected'] += int(not pending)
            counts['pending'] += int(pending)
            counts['abnormal'] += int(w['abnormal'])
            counts['disagreement'] += int(conflict)
            counts['closed'] += int(closed)
            include = {'all':True,'priority':not closed and (w['abnormal'] or conflict or
                       w['stage'] in ('待复测','待核查结论','待结案核对')),
                       'disagreement':conflict, 'pending':pending, 'closed':closed,
                       'retest':w['stage']=='待复测', 'incomplete':w['stage']=='待补录 / 判定'}
            if include.get(filter_by,False):
                queue.append(dict(sample_id=sid,batch=bid,stage=w['stage'],disagreement=conflict,
                                  domains=[k for k,v in f['domains'].items() if v]))
    queue.sort(key=lambda x:not x['disagreement'])
    start = (page-1)*20
    return dict(counts=counts,batches=list(groups.values()),total=len(queue),items=queue[start:start+20],
                page=page,pages=max(1,(len(queue)+19)//20),source=source,origin=origin)
