"""Chapter 4 within-batch AUC and allocation replay from held-out scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score

a=Path(__file__).resolve().parents[1]/'outputs/thesis_v73_20261214/analysis'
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

