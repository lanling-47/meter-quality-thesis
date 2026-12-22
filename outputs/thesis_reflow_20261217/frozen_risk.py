"""Sensitivity of the frozen list to as-of matching, never to an intervention. Run after reflow_check.py."""
import sys,math,csv,json,hashlib,bisect
from pathlib import Path
from datetime import datetime
import torch, numpy as np
D=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else D.parents[1]
R=root/'outputs/meter_samples_reflow_v73_20261214'
app=root/'meter-quality-system/remf_app'
sys.path[:0]=[str(app),str(app/'research_bundle')]
from research_runtime import Ensemble,temperature
torch.set_num_threads(1)
model=Ensemble(app/'research_bundle','cpu')
c=model.cfg
assert c['seeds']==[17,43,101]
def readcsv(f):
    with f.open(encoding='utf-8-sig') as h:yield from csv.DictReader(h)
def save(f,data):
    with (D/f).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
frozen=root/'outputs/thesis_v73_20261214/analysis/risk_predictions.csv'
ref={r['sample_id']:r for r in readcsv(frozen) if r['model']=='debias'}
assert len(ref)==2500
win={}
for ln in (R/'feedback/feedback_windows.jsonl').open(encoding='utf8'):
    w=json.loads(ln)
    if w['split']!='test':continue
    rows=w['rows'];t0=datetime.fromisoformat(rows[0]['timestamp'])
    ts=np.array([(datetime.fromisoformat(r['timestamp'])-t0).total_seconds() for r in rows])
    ar=np.asarray([r['values'] for r in rows])
    # Sliding statistics calculated independently using explicit centred OLS.
    vals=np.empty((len(rows),4,3))
    for h in range(2,len(rows)):
        sel=(ts>=ts[h]-60)&(ts<=ts[h])
        t=ts[sel];xx=ar[sel];tt=t-t.mean()
        vals[h,:,0]=ar[h]
        vals[h,:,1]=xx.std(axis=0)
        vals[h,:,2]=(tt@(xx-xx.mean(0)))/(tt@tt)
    win[w['window_id']]=(t0,ts,vals)
speed=[90,99,100,101,110]
raw={s:[] for s in speed}
ids=[];invalid=[];diff=0
for a,b in zip(readcsv(R/'source_mapping.csv'),readcsv(R/'production.csv'),strict=True):
    if a['split']!='test':continue
    uid=a['sample_id'];ids.append(uid)
    assert uid==b['sample_id'] and uid in ref
    y=np.array([float(b[k]) for k in c['features']])
    assert y[12]==100
    r=y[14:26:2]+(y[26]-y[28]);d=y[15:26:2]+(y[27]-y[29])
    mag=np.r_[abs(r),abs(r-100*math.sqrt(3)*math.pi*d/10800)]
    vector=np.r_[y,mag.max(),mag.mean()]
    t0,ts,vals=win[a['source_window_id']]
    j=((datetime.fromisoformat(a['scenario_entry_at'])-t0).total_seconds()-75)/18
    assert j.is_integer() and 0<=j<20
    for s in speed:
        z=vector.copy()
        for k,x in enumerate([1790,3000,3850,4650]):
            target=75+(300*j+x)*6/s
            h=np.searchsorted(ts+2,target,side='right')-1
            assert h>=2
            if target-ts[h]>18:
                invalid.append((uid,s,k+1,target-ts[h]))
            z[3*k:3*k+3]=vals[h,k]
        assert np.array_equal(z[12:],vector[12:])
        if s==100:diff=max(diff,float(abs(vector-z).max()))
        raw[s].append(z)
print('Missing',invalid,'maximum baseline feature error',diff)
assert len(ids)==2500 and diff<1e-9 and len(invalid)==1 and invalid[0][1]==110
common=[i for i,u in enumerate(ids) if u!=invalid[0][0]]
assert len(common)==2499
cols=['any','metering','communication','display']
mu,sd=c['scalers']['x']
@torch.inference_mode()
def predict(x):
    r=torch.tensor((np.array(x)-mu)/sd,dtype=torch.float32)
    y=torch.stack([m(r)['risk_logits'].double().softmax(-1) for m in model.models]).mean(0)
    p=temperature(y,c['risk_temperature']).numpy()
    return np.column_stack([1-p[:,0]]+[p[:,[j for j in range(8) if j&mask]].sum(1) for mask in (1,2,4)])
def first(x,ix):
    order=sorted(ix,key=lambda i:(-x[i],ids[i]))
    assert x[order[499]]>x[order[500]]
    return set(order[:500])
p={s:predict([raw[s][i] for i in common]) for s in speed}
baseline=predict(raw[100]);prior=np.array([[float(ref[u]['p_'+k]) for k in cols] for u in ids])
err=float(abs(prior-baseline).max())
print('frozen error',err)
assert err<1e-6
for k in range(4):
    assert first(prior[:,k],range(2500))==first(baseline[:,k],range(2500))
    assert first(prior[common,k],range(2499))==first(p[100][:,k],range(2499))
rows=[]
for s in speed:
    for k,target in enumerate(cols):
        base=p[100][:,k];y=p[s][:,k]
        a=first(base,range(2499));b=first(y,range(2499))
        delta=100*abs(y-base)
        rows.append(dict(speed_cm_min=s,target=target,common_n=len(common),ref_n=len(a),retained=len(a&b),replaced=len(a-b),
          median_abs_pp=round(float(np.median(delta)),6),mean_abs_pp=round(float(delta.mean()),6),
          p95_abs_pp=round(float(np.sort(delta)[math.ceil(.95*len(delta))-1]),6),max_abs_pp=round(float(delta.max()),6)))
        if k==0:print(rows[-1])
save('risk_stability.csv',rows)
(D/'frozen_check.json').write_text(json.dumps(dict(baseline_max_feature_error=diff,baseline_max_prob_error=err,
reference_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),temperature=c['risk_temperature'],seeds=c['seeds'],
missing_n=len(invalid),missing_lag_s=invalid[0][-1],missing_channel=invalid[0][2],missing_speed=110,common_n=len(common)),indent=2),encoding='utf8')

