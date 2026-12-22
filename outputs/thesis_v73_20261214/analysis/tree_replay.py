"""Replay original public models in their own runtime on the unchanged secondary draws."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np, pandas as pd, json, hashlib, joblib
from scipy.special import softmax
HERE=Path(__file__).resolve().parent
O=HERE.parents[1]/'meter_display_v73_20261214'
D=HERE.parents[1]/'meter_samples_reflow_v73_20261214'
P=O/'public'
def read(f): return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
lock=read(P/'test_complete.json')
assert sha(P/'frozen_models.json')==lock['frozen_sha256']
for k,v in lock['outputs'].items(): assert sha(P/k)==v
config=read(P/'frozen_models.json')
codes=read(D/'model_contract.json')['causes']
cols=['p_'+c for c in codes]
models={}
for key in ['fused_LightGBM','fused_RandomForest']:
    entry=config['models'][key]
    path=P/'models'/(key+'.joblib')
    assert sha(path)==entry['sha256']
    models[key]=joblib.load(path)
refs=pd.read_csv(P/'test_predictions.csv')
scenarios={'test':D/'production.csv','standard':O/'stress/replicas.csv',**{n:O/'sensitivity'/n/'replicas.csv' for n in ('threshold_low','threshold_high','alternative_topology')}}
rows=[]
for sc,path in scenarios.items():
    d=pd.read_csv(path)
    if sc=='test': d=d[d.split=='test']
    d=d[d.eligible_single_cause_label==1].copy()
    assert d.sample_id.is_unique
    for key,group in models.items():
        entry=config['models'][key]
        p=np.zeros((len(d),8))
        for model in group:p[:,model.classes_]+=model.predict_proba(d[entry['features']])/len(group)
        p=softmax(np.log(p.clip(1e-12))/entry['temperature'],axis=1)
        if sc=='test':
            ref=refs[(refs.inputs=='fused')&(refs.algorithm==key[6:])].set_index('sample_id').loc[d.sample_id]
            assert (ref.confirmed_cause_code.values==d.confirmed_cause_code.values).all()
            assert np.max(np.abs(p-ref[cols].values))<1e-7
        res=d[['sample_id','batch_id','confirmed_cause_code']].copy()
        res[cols]=p
        rows.append(res.assign(scenario=sc,model=key[6:]))
pd.concat(rows).to_csv(HERE/'tree_replay.csv',index=False)
print('verified archived test probabilities and all four secondary scenarios')
