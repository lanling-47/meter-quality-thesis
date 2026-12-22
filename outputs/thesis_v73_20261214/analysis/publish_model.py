"""Package the existing V7.3 checkpoint ensemble and export the independent observation-only LightGBM. Does not train."""
from pathlib import Path
import hashlib, json, shutil, os, joblib
import numpy as np, pandas as pd
A=Path(__file__).resolve().parent
root=Path(os.environ.get('THESIS_ROOT',A.parents[2]))
out=root/'outputs'
app=root/'meter-quality-system/remf_app'
D=out/'meter_samples_reflow_v73_20261214'
O=out/'meter_display_v73_20261214'
R=out/'meter_display_model_repair_20261214'
V=root/'meter-quality-system/experiments/meter_generator_reflow_v73'
B=app/'research_bundle'
B.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name,o): (B/name).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cfg=read(O/'neural/inputs.json')
freeze=read(R/'replay/frozen.json')
assert digest(D/'production.csv')==freeze['dataset_hash']==read(A/'audit.json')['production']
assert freeze['chosen_tag']=='debias' and freeze['selected_conditional_heads']==['lcd']
assert digest(O/'neural/inputs.json')==read(R/'train_protocol.json')['scalers']
cols=cfg['mfg'];obs=cfg['obs'];causes=cfg['causes']
z=pd.read_csv(D/'production.csv',float_precision='round_trip')
assert z.sample_id.is_unique and len(z)==15000 and z.y_any_fail.sum()==3957
z[['sample_id','batch_id']+cols+obs].to_csv(B/'demo.csv',index=False,encoding='utf-8-sig')
train=z.query("split=='train'")[cols]
val=pd.read_csv(A/'predictions.csv').query("split=='validation' and model=='Hybrid'")
assert len(val)==197
idx=[causes.index(c) for c in val.confirmed_cause_code]
scores=np.sort(1-val[['p_'+c for c in causes]].values[np.arange(197),idx])
thresholds={}
for level in (.90,.95,.98):
    k=int(np.ceil((len(val)+1)*level))
    thresholds[str(level)]=dict(calibration_n=len(val),order_k=k,threshold=1-float(scores[k-1]))
w=[]
for seed in [17,43,101]:
    p=R/'neural'/f'debias_{seed}.pt'
    assert digest(p)==read(p.with_suffix('.json'))['sha256']
    w.append(p.name);shutil.copyfile(p,B/p.name)
deep=(V/'deep_v7.py').read_text(encoding='utf-8-sig')
eddy=(V/'evidence_v7.py').read_text(encoding='utf-8-sig')
ds=eddy[eddy.index('def ds_combine_opinions('):eddy.index('class SymptomGuidedEvidentialDualTaskNet')].strip()
deep=deep.replace('        from evidence_v7 import ds_combine_opinions','').replace('nn.LayerNorm(in_dim) if in_dim > 1 else nn.Identity()','nn.Identity()')
(B/'v73_model.py').write_text('from typing import Tuple\n'+deep+'\n\n'+ds+'\n',encoding='utf8')
lgb=read(O/'public/frozen_models.json')['models']['observations_LightGBM']
fp=O/'public/models/observations_LightGBM.joblib'
assert digest(fp)==lgb['sha256'] and lgb['features']==obs
def tree(root):
    a={k:[] for k in ['feature','threshold','left','right','value']}
    def insert(n):
        k=len(a['feature'])
        for name in a:a[name].append(0)
        if 'leaf_value' in n:
            a['feature'][k]=-1;a['value'][k]=n['leaf_value']
        else:
            assert n['decision_type']=='<=' and n['missing_type']!='Zero'
            a['feature'][k]=n['split_feature'];a['threshold'][k]=n['threshold']
            a['left'][k]=insert(n['left_child']);a['right'][k]=insert(n['right_child'])
        return k
    insert(root)
    return a
review=dict(file='review_lightgbm.json',full_name='仅首检观测 LightGBM 独立复核',version='LightGBM-O12-v7.3',scope='12项首检原值，独立三种子集成，仅供复核。',temperature=lgb['temperature'])
forests=[]
for model in joblib.load(fp):
    assert model.classes_.tolist()==list(range(8))
    forests.append(dict(trees=[tree(t['tree_structure']) for t in model.booster_.dump_model()['tree_info']]))
assert len(forests)==3
save(review['file'],dict(**review,models=forests,observations=obs,causes=causes))
manifest=read(app/'model_bundle/workbook_manifest.json')[0]
labels=dict(zip(manifest['fields'],manifest['headers']))
labels.update(conveyor_scenario_cm_min='场景输送速度(cm/min)',comm_trials='通信试验总帧数',lcd_expected_segments='预期显示段数')
for i in range(1,5):
    for key,title in [('feedback_reference','设备反馈读数'),('trailing_std','前60秒标准差'),('trailing_slope_per_s','前60秒斜率(读数/s)')]:
        labels[f'reflow_point_{i}_{key}']=f'测点{i}'+title
labels={k:labels[k] for k in ['sample_id','batch_id']+cols+obs+['comm_trials','lcd_expected_segments']}
met=pd.read_csv(A/'metrics.csv').query("split=='test' and model=='Hybrid'").iloc[0]
risk=[]
for r in pd.read_csv(A/'risk_metrics.csv').query("model=='debias'").itertuples():
    risk.append(dict(cohort='test',event=r.target,n=r.total,events=r.events,auc=r.auc,top_fifth_events=int(r.selected),brier=r.brier,constant_brier=r.constant))
ver='Meter-v7.3-20261214'
ct=dict(version=ver,features=cols,observations=obs,causes=causes,groups=cfg['groups'],scalers=cfg['scalers'],labels=labels,
     seeds=[17,43,101],source_sha256=freeze['dataset_hash'],demo_sha256=digest(B/'demo.csv'),weights=w,
     full_name='带显示条件重排的跨工艺自注意力证据网络',review_baseline=review,
     temperature=freeze['temperature'],risk_temperature=float(pd.read_csv(A/'checkpoints.csv').query("tag=='debias'").risk_temperature.iloc[0]),
     lcd=read(R/'replay/conditional_heads.json')['lcd'],risk=risk,
     diagnosis_profile=dict(name='跨工艺证据网络与显示条件重排',version=ver+'-diagnosis'),
     risk_profile=dict(name='跨工艺证据网络检前分支',version=ver+'-risk'),
     diagnosis={k:float(met[k]) for k in ['top1','top2','top3','macro_f1','nll','ece','brier']},
     lac_protocol=dict(score='final_class_probability',thresholds=thresholds,validation_reused=True,empty_set='include_top1',scope='观察覆盖，仅作参考'),
     ranges=[train.quantile(q).tolist() for q in (0,.01,.99,1)])
save('contract.json',ct)
save('hashes.json',{f:digest(B/f) for f in ['contract.json','v73_model.py',review['file'],*w]})
print(ct['version'],ct['lac_protocol'],len(cols),len(obs),len(z))
