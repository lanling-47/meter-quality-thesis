"""Reproduce two retrospective comparisons from the frozen v7.3 files.

Run with the project's Python and pass the project root as the first argument.
This script reads only the archived tables and prints aggregate results.
It neither fits nor selects any model. The resampling intervals are conditional
on the frozen models and the available days. No multiple comparison adjustment.
"""
import sys
import hashlib
import platform
import scipy, sklearn
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score
import pandas as pd, numpy as np, json
from scipy.special import expit
from pathlib import Path
base=Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[3])
a=base/'outputs/thesis_v73_20261214/analysis'
print("Python", platform.python_version(),"pandas",pd.__version__,"numpy",np.__version__,"scipy",scipy.__version__,"sklearn",sklearn.__version__)
for file in [a/'predictions.csv',a/'risk_predictions.csv',base/'outputs/meter_samples_reflow_v73_20261214/production.csv',base/'outputs/meter_display_model_repair_20261214/replay/conditional_heads.json']:
    print(hashlib.sha256(file.read_bytes()).hexdigest(),file.relative_to(base))
df=pd.read_csv(a/'predictions.csv')
prod=pd.read_csv(base/'outputs/meter_samples_reflow_v73_20261214/production.csv').set_index('sample_id',verify_integrity=True)
H=json.loads((base/'outputs/meter_display_model_repair_20261214/replay/conditional_heads.json').read_text())['lcd']
fields=[c for c in df.columns if c.startswith('p_')]
assert fields==['p_CT_CALIBRATION','p_SAMPLING_SOLDER','p_PCB_RESIDUE','p_RS485_JOINT','p_LCD_CONTACT','p_POWER_SUPPLY','p_RS485_DEVICE','p_LCD_DRIVER']
def setup(s):
    global d,y,samples,w,reorder
    df1=df[df.split==s]
    samples=df1[df1.model=='Hybrid'].set_index('sample_id',verify_integrity=True).sort_index()
    d=prod.loc[samples.index]
    assert (samples.batch_id==d.batch_id).all() and (samples.confirmed_cause_code==d.confirmed_cause_code).all()
    assert len(d)==len(prod[prod.split.eq(s)&prod.eligible_single_cause_label.eq(1)])
    y=np.array([fields.index('p_'+c) for c in samples.confirmed_cause_code])
    m=d.lcd_missing_segments.to_numpy(float)
    features=np.c_[m,np.log1p(m),np.maximum(m-6,0),np.maximum(6-m,0),m==6,m==7,d[['lcd_incoming_lot_margin_proxy','placement_offset_sim_mm','aoi_wetting_fraction_sim']].values]
    q=expit(((features-H['mean'])/H['scale'])@np.array(H['coef'][0])+H['intercept'][0])
    def reorder(p):
        out=p.copy()
        mass=p[:,[4,7]].sum(1)
        out[:,4]=mass*(1-q)
        out[:,7]=mass*q
        assert abs(out.sum(1)-1).max()<2e-6
        return out
    batch,bi=np.unique(samples.batch_id,return_inverse=True)
    rng=np.random.default_rng(20261214)
    K=len(batch)
    w=np.stack([np.bincount(rng.integers(0,K,K),minlength=K)[bi] for _ in range(2000)])
    print(s,len(y),K)
    def get(key):
        rows=df1[df1.model==key].set_index('sample_id',verify_integrity=True).loc[samples.index]
        assert (rows.batch_id==d.batch_id).all() and (rows.confirmed_cause_code==d.confirmed_cause_code).all()
        return rows[fields].to_numpy()
    ps={k:get(k) for k in ['RandomForest','LightGBM','debias','Hybrid']}
    err=abs(ps['Hybrid']-reorder(ps['debias'])).max()
    print('recovery error',err)
    assert err<2e-6
    return ps
def scores(p):
    pred=p.argmax(1)
    rank=(np.argsort(-p,axis=1,kind='stable')==y[:,None]).argmax(1)+1
    return np.c_[(rank==1).astype(float),(rank<=2).astype(float),-np.log(p[np.arange(len(p)),y].clip(1e-12)), ((p-np.eye(8)[y])**2).sum(1)]
def brief(p):
    r=scores(p)
    hot=np.eye(8)
    f1=(2*(hot[y]*hot[p.argmax(1)]).sum(0)/np.maximum((hot[y]+hot[p.argmax(1)]).sum(0),1)).mean()
    return np.r_[r[:,:2].sum(0), f1, r[:,2:].mean(0),r[y==4,0].sum(),r[y==7,0].sum()].round(5)
def paired(new,old):
    change=scores(new)-scores(old)
    return np.vstack([change.mean(0), np.percentile((w@change)/w.sum(1)[:,None],[2.5,97.5],axis=0)]).round(5)

# Apply the identical, unmodified display classifier to each probability vector.
for s in ('validation','test'):
    ps=setup(s)
    print('Top1 Top2 Macro-F1 NLL Brier LCD_CONTACT LCD_DRIVER')
    for k in ['RandomForest','LightGBM','debias']:
        p=ps[k]
        r=reorder(p)
        print(k, 'base:', *brief(p),'reranked:', *brief(r))
        print('Differences for Top1 rate, Top2 rate, NLL and Brier: estimate, 2.5%, 97.5%')
        print('Rerank minus original:',paired(r,p))
        if k!='debias':
            print('Network reranked minus tree reranked:',paired(reorder(ps['debias']),r))

# Conditional AUC pools event/non-event pairs from the same batch.
# For each model and each event, preserve the number of selected units per batch.
# Under uniform sampling without replacement per batch, the total is a sum of
# independent hypergeometric counts, so the randomization reference is exact.
df=pd.read_csv(a/'risk_predictions.csv')
def read(m):
    d=df[df.model.eq(m)].sort_values(['batch_id','sample_id'])
    assert d.sample_id.nunique()==len(d)==2500 and d.groupby('batch_id').size().eq(20).all()
    return d.reset_index(drop=True)
ref=read('debias')
assert set(ref.sample_id)==set(prod[prod.split=='test'].index)
assert ref.batch_id.tolist()==prod.loc[ref.sample_id].batch_id.tolist()
for key,label in zip(['any','metering','communication','display'],['y_any_fail','y_metering_fail','y_communication_fail','y_display_fail']):
    assert ref['y_'+key].tolist()==prod.loc[ref.sample_id,label].tolist()
rg=np.random.default_rng(20261214)
W=np.stack([np.bincount(rg.integers(0,125,125),minlength=125) for _ in range(2000)])
def interval(x):
    return np.percentile(x,[2.5,97.5]).round(4)
for ykey in ['any','metering','communication','display']:
    print(ykey)
    y=ref['y_'+ykey].values.reshape(-1,20)
    pairs=(y[:,:,None]==1)&(y[:,None,:]==0)
    n=pairs.sum((1,2))
    print('events, n_batch, n_pairs, rand',y.sum(),(n>0).sum(),n.sum(),y.sum()/5)
    for m in ('debias','logistic'):
        d=read(m)
        assert d.sample_id.equals(ref.sample_id) and np.array_equal(y.ravel(),d['y_'+ykey].values)
        p=d['p_'+ykey].values.reshape(-1,20)
        delta=p[:,:,None]-p[:,None,:]
        u=((1.*(delta>0)+0.5*(delta==0))*pairs).sum((1,2))
        hit=np.take_along_axis(y,np.argsort(p,axis=-1,kind='stable')[:,-4:],axis=-1).sum(1)
        top=y.ravel()[np.argsort(p.ravel(),kind='stable')[-500:]].sum()
        print(m,'global',round(roc_auc_score(y.ravel(),p.ravel()),4),top,'auc_w',round(u.sum()/n.sum(),4),interval(W@u/(W@n)),'equal batch',round((u[n>0]/n[n>0]).mean(),4),'n4', hit.sum(),'diff vs rand',interval(W@(hit-y.sum(1)*.2)),'ties',np.sum(np.diff(np.sort(p),axis=-1)[:,-4]==0))
        order=np.argsort(p.ravel(),kind='stable')
        assert p.ravel()[order[-500]] > p.ravel()[order[-501]]
        sel=np.zeros(2500,bool)
        sel[order[-500:]]=True
        counts=sel.reshape(125,20).sum(1)
        hits=y.sum(1)
        rand=(counts*hits/20).sum()
        dist=np.array([1.])
        for slots,nfail in zip(counts,hits):
            pmf=hypergeom.pmf(np.arange(min(slots,nfail)+1),20,nfail,slots)
            dist=np.convolve(dist,pmf)
        assert abs(dist.sum()-1)<1e-8 and abs(dist@np.arange(len(dist))-rand)<1e-6
        print('same batch quotas: expected',round(rand,2),'observed minus expected',round(top-rand,2),'central 95 percent randomization bounds',np.searchsorted(dist.cumsum(), [.025,.975]))
        if m=='debias': hu,hh=u,hit
        else: print('net-model', interval(W@(hu-u)/(W@n)),interval(W@(hh-hit)))

