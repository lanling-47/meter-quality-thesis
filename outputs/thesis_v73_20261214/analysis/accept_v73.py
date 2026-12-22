"""Compare the CPU worker with frozen research archives, sample by sample."""
from pathlib import Path
import sys, os, tempfile, csv, json
import numpy as np, pandas as pd
A=Path(__file__).resolve().parent
root=Path(os.environ.get('THESIS_ROOT',A.parents[2]))
sys.path.insert(0,str(root/'meter-quality-system'))
from remf_app.schema import FEATURES, OBS, CAUSES, clean_row, BUNDLE, META
from remf_app.inference import Inference
os.environ.update(REMF_INFERENCE_PYTHON=sys.executable,PYTHONDONTWRITEBYTECODE='1')
codes=[r['code'] for r in CAUSES]
cols=['p_'+c for c in codes]
df=pd.read_csv(A/'predictions.csv')
diag=df.query("split=='test' and model=='Hybrid'").set_index('sample_id')
lgb=df.query("split=='test' and model=='obs_LightGBM'").set_index('sample_id')
risk=pd.read_csv(A/'risk_predictions.csv').query("model=='debias'").set_index('sample_id')
with (BUNDLE/'demo.csv').open(encoding='utf-8-sig',newline='') as f:
    v={r['sample_id']:clean_row(r)['values'] for r in csv.DictReader(f)}
assert len(v)==15000 and len(diag)==189 and len(risk)==2500
cases=[];rows=[];ex={}
def run(api):
    for sid,s in diag.iterrows():
        a=api.predict(v[sid]);y=codes.index(s.confirmed_cause_code)
        p=np.array(a['probabilities']);ref=s[cols].values.astype(float)
        q=np.array(a['review_baseline']['probabilities']);t=lgb.loc[sid,cols].values.astype(float)
        order=np.argsort(-ref,kind='stable')
        z=dict(sample_id=sid,truth=y,choice=p.argmax(),tree=q.argmax(),
               p_error=abs(p-ref).max(),tree_error=abs(q-t).max(),match=ref.argmax()==p.argmax(),
               tree_match=t.argmax()==q.argmax(),top2=codes[y] in a['first_two'],order_match=a['first_two']==[codes[j] for j in order[:2]])
        for level,cut in META['lac_protocol']['thresholds'].items():
            li=a['lac'][level]
            z['match_'+level]=li==([codes[j] for j in order if ref[j]>=cut['threshold']] or [codes[order[0]]])
            z['hit_'+level]=codes[y] in li
            z['size_'+level]=len(li)
        cases.append(z)
        if sid in ['SIM73-U013801','SIM73-U013150','SIM73-U014330','SIM73-U014046']:
            old={k:v[sid][k] for k in FEATURES}
            ex[sid]=dict(diag=a,risk=api.predict(old,task='preinspection'),initial=old['rs485_incoming_lot_margin_proxy'],modified=.700,
                         scenario=api.predict(dict(old,rs485_incoming_lot_margin_proxy=.700),task='preinspection'))
    for sid,s in risk.iterrows():
        x={k:v[sid][k] for k in FEATURES}
        z=api.predict(x,task='preinspection')
        q=np.array(z['probabilities'])
        expected=s[['p_any','p_metering','p_communication','p_display']].values.astype(float)
        rows.append(dict(sample_id=sid,max_error=float(np.max(np.abs(q-expected))),**dict(zip(['any','metering','communication','display'],q))))
    print(api.health['hardware'])
with tempfile.TemporaryDirectory() as folder:
    api=Inference(Path(folder))
    try:run(api)
    finally:api.close()
z=pd.DataFrame(cases); riskrows=pd.DataFrame(rows)
z.to_csv(A/'accept_diagnosis.csv',index=False);riskrows.to_csv(A/'accept_risk.csv',index=False)
(A/'current_cases.json').write_text(json.dumps(ex,ensure_ascii=False,indent=2),encoding='utf8')
summary=dict(diag=len(z),risk=len(rows),version=META['version'],max_diag=float(z.p_error.max()),max_tree=float(z.tree_error.max()),max_risk=float(riskrows.max_error.max()),first=int((z.truth==z.choice).sum()),first_two=int(z.top2.sum()),tree=int((z.truth==z.tree).sum()),disagree=int((z.choice!=z.tree).sum()),primary_only=int(((z.choice==z.truth)&(z.tree!=z.truth)).sum()),tree_only=int(((z.choice!=z.truth)&(z.tree==z.truth)).sum()),matches={c:int(z[c].sum()) for c in z if 'match' in c or 'hit_' in c or 'size_' in c})
print(summary)
(A/'software_acceptance.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
assert min(z[c].sum() for c in z if 'match' in c)==189 and summary['first']==162 and summary['first_two']==188 and summary['tree']==149
assert max(summary['max_tree'],summary['max_risk'],summary['max_diag'])<1e-5
