"""Read-only lineage replay. Python 3.10+. Optional argument: frozen sample directory."""
from pathlib import Path
from datetime import datetime
import bisect,sys,hashlib,json,csv,math,statistics,collections
D=Path(__file__).resolve().parent
R=Path(sys.argv[1]) if len(sys.argv)>1 else D.parent/'meter_samples_reflow_v73_20261214'
def read(p):return json.loads((R/p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
mf=read('feedback/feedback_manifest.json')
pr=read('effective_protocol.json')
assert sha('feedback/feedback_windows.jsonl')==mf['windows_sha256']
for name in ['production.csv','source_mapping.csv']:
    assert sha(name)==read('data_hashes.json')[name]
def write(name,rows):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# 2026-12-16, transcribed from the report's six-row summary (not obtained by digitizing its plot).
probes=[(77,102,65,245.5),(79,103,65,243.5),(80,103,63,243.0),
        (74,102,67,245.6),(77,105,63,243.1),(74,101,68,246.4)]
names=['rise_25_150_s','soak_100_180_s','reflow_217_s','peak_degC']
ranges=[(80,140),(90,120),(50,90),(235,255)]
write("probes.csv",[dict(probe=i+1,**dict(zip(names,vs)),rise_minus_80_s=vs[0]-80) for i,vs in enumerate(probes)])
rows=[dict(field=n,low=l,high=h,minimum=min(x),mean=round(statistics.mean(x),3),maximum=max(x),span=round(max(x)-min(x),3),inside=sum(l<=v<=h for v in x)) for n,(l,h),x in zip(names,ranges,zip(*probes))]
write('window_check.csv',rows)
assert [r['inside'] for r in rows]==[1,6,6,6]
print(rows)
sp=[130,150,175,175,175,200,220,250,265,250]
lengths=[45]*8+[50,50]
write('recipe.csv',[dict(zone=k+1,set_upper_degC=v,set_lower_degC=v,reported_length_cm=L,nominal_travel_s=0.6*L) for k,(v,L) in enumerate(zip(sp,lengths))])
assert sum(lengths)==460
# Reference trajectory. The pitch is kept in mm at every speed; the interval in seconds therefore changes.
pp=pr['virtual_transport']; positions=pr['layout']['point_positions_from_left_mm']
assert (pp['entry_offset_seconds'],pp['board_pitch_mm'],pp['logging_delay_seconds'],pp['maximum_matching_lag_seconds'],pp['speed_cm_min'])==(75,300,2,18,100)
assert positions==[1790,3000,3850,4650]
speed=(90,99,100,101,110)
fromiso=datetime.fromisoformat
windows={}
for ln in (R/'feedback/feedback_windows.jsonl').open(encoding='utf-8'):
    w=json.loads(ln); v=w['rows']; t0=fromiso(v[0]['timestamp'])
    ts=[(fromiso(r['timestamp'])-t0).total_seconds() for r in v]
    assert len(ts)==100 and all(10<=b-a<=18 and a.is_integer() for a,b in zip(ts,ts[1:]))
    windows[w['window_id']]=(ts,v,t0,w['split'])
def csv_read(name):
    with (R/name).open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
tally=collections.defaultdict(list)
seen=collections.Counter()
map_check={};last={};npoints=0;ids=set()
for rec,prod in zip(csv_read('source_mapping.csv'),csv_read('production.csv'),strict=True):
    key=rec['source_window_id']; ts,v,origin,part=windows[key]
    assert prod['sample_id']==rec['sample_id'] and prod['split']==rec['split']==part
    assert rec['sample_id'] not in ids; ids.add(rec['sample_id'])
    assert map_check.setdefault(key,rec['batch_id'])==rec['batch_id']
    j=seen[key]; seen[key]+=1
    assert (fromiso(rec['scenario_entry_at'])-origin).total_seconds()==75+j*18
    base=json.loads(rec['lineage'])
    for k,x in enumerate(positions):
        ix=base[k]; npoints+=1
        orig=bisect.bisect_right(ts,(75-2)+(300*j+x)*6/100)-1
        old=v[orig]['values'][k]
        assert v[orig]['source_row']==ix['source_row'] and ix['point']==k+1
        assert float(prod['reflow_point_%d_feedback_reference'%(k+1)])==old
        assert [r['source_row'] for r in v[bisect.bisect_left(ts,ts[orig]-60):orig+1]]==ix['trailing_source_rows']
        for s in speed:
            # Exact integer comparison prevents loss of events exactly on the delay boundary.
            offset_num=75*s+6*(300*j+x)
            index=bisect.bisect_right(ts,(offset_num-2*s)//s)-1
            assert index>=0 and ts[index]*s<=offset_num-2*s and (index==99 or ts[index+1]*s>offset_num-2*s)
            lag=(offset_num-s*ts[index])/s
            assert 2<=lag and ts[-1]>=75+6*(300*j+5750)/s+30
            assert index-bisect.bisect_left(ts,ts[index]-60)+1>=3
            row_changed=int(v[index]['source_row']!=ix['source_row'])
            delta=round(abs(v[index]['values'][k]-old),8)
            assert not delta or row_changed
            if s==100:assert not row_changed and lag==round(ix['matching_lag_seconds'],6)
            tally[s].append((row_changed,delta,lag,k+1,part))
assert npoints==60000 and len(seen)==750 and set(seen.values())=={20} and len(set(map_check.values()))==750
def summarize(s,rows,ch='all',split='all'):
    fail=sum(x[2]>18 for x in rows);rows=[x for x in rows if x[2]<=18]
    n=len(rows);d=sorted(x[1] for x in rows)
    a=sum(x[0] for x in rows);b=sum(z>0 for z in d)
    return dict(speed_cm_min=s,channel=ch,split=split,failed=fail,n=n,row_changed=a,value_changed=b,new_row_same_value=a-b,
        row_changed_pct=round(100*a/n,3),value_changed_pct=round(100*b/n,3),max_lag_s=round(max(x[2] for x in rows),4),
        min_lag_s=round(min(x[2] for x in rows),4),med_abs=statistics.median(d),p95_abs=d[math.ceil(.95*n)-1])
summary=[summarize(s,tally[s]) for s in speed]
for a in summary:print(a)
write('speed_summary.csv',summary)
write('speed_detail.csv',[summarize(s,[v for v in tally[s] if v[3]==k and v[4]==split],k,split) for s in speed for k in range(1,5) for split in ['train','validation','test']])

