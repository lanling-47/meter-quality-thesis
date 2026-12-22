"""Post-hoc checks. Draw whole batches and reuse the same indices for both methods."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from math import ceil
here = Path(__file__).resolve().parent
def save(name,rows): pd.DataFrame(rows).to_csv(here/(name+'.csv'),index=False,encoding='utf-8-sig')
p = pd.read_csv(here/'predictions.csv')
cols = [c for c in p if c.startswith('p_')]
out=[]; bydate=[]
for m,g in p.groupby('model'):
    va=g[g.split=='validation']; te=g[g.split=='test']
    assert len(va)==197 and len(te)==189
    probs=te[cols].to_numpy()
    yt=np.array([cols.index('p_'+c) for c in te.confirmed_cause_code])
    assert np.isclose(probs.sum(1),1,atol=1e-5).all()
    for day in ['all']+sorted(va.source_date.unique()):
        cal=va[va.source_date!=day]
        y=np.array([cols.index('p_'+c) for c in cal.confirmed_cause_code])
        s=1-cal[cols].to_numpy()[np.arange(len(y)),y]
        for gamma in [.90,.95,.98]:
            k=ceil((len(cal)+1)*gamma)
            q=np.sort(s)[k-1] if k<=len(s) else np.inf
            chosen=1-probs<=q
            n_empty=int((chosen.sum(1)==0).sum())
            chosen[np.arange(len(te)),probs.argmax(1)]=True
            hits=int(chosen[np.arange(len(yt)),yt].sum())
            row=dict(model=m,omitted=day,ncal=len(cal),nominal=gamma,k=k,q=q,empty=n_empty,
                hit=hits,items=int(chosen.sum()),mean=chosen.sum()/len(te),
                single=int((chosen.sum(1)==1).sum()),max=int(chosen.sum(1).max()))
            (out if day=='all' else bydate).append(row)
save('list_metrics',out);save('list_date_checks',bydate)
x=pd.read_csv(here/'risk_predictions.csv')
models=['debias','logistic','light']
xx={m:x[x.model==m].sort_values('sample_id').reset_index(drop=True) for m in models}
ref=xx['debias']
batches,idx=np.unique(ref.batch_id,return_inverse=True); nb=len(batches)
assert nb==125 and np.all(np.bincount(idx)==20)
rng=np.random.default_rng(20261214)
w=np.stack([np.bincount(rng.integers(nb,size=nb),minlength=nb) for _ in range(2000)])
def calc(p,y):
    # exact weighted AUC, ties count one half. Re-select a fifth of the duplicated observations.
    order=np.argsort(p,kind='stable'); yy=y[order]
    group=np.unique(p[order],return_index=True)[1]
    all_m=[]
    for block in np.array_split(w,20):
        weights=block[:,idx[order]]
        pos=np.add.reduceat(weights*yy,group,axis=1)
        neg=np.add.reduceat(weights*(1-yy),group,axis=1)
        auc=(pos*(neg.cumsum(1)-neg/2)).sum(1)/(pos.sum(1)*neg.sum(1))
        bs=(weights*(p[order]-yy)**2).sum(1)/weights.sum(1)
        count=(np.clip(weights.cumsum(1)-2000,0,weights)*yy).sum(1)
        all_m.append(np.c_[auc,bs,count])
    return np.vstack(all_m),np.array([roc_auc_score(y,p),np.mean((y-p)**2),yy[-500:].sum()])
audit=[]
for target in ['any','metering','communication','display']:
    y=ref['y_'+target].values
    aligned={}
    for m,g in xx.items():
        assert (g.sample_id==ref.sample_id).all() and (y==g['y_'+target]).all()
        aligned[m]=calc(g['p_'+target].values,y)
    for m in models+['vs_logistic','vs_light']:
        if m in models: a,b=aligned[m]
        else: a,b=[i-j for i,j in zip(aligned['debias'],aligned[m[3:]])]
        for j,stat in enumerate(['auc','brier','selected']):
            lo,hi=np.quantile(a[:,j],[.025,.975])
            audit.append(dict(target=target,model=m,metric=stat,estimate=b[j],low=lo,high=hi))
save('risk_batch_checks',audit)
print('Finished 125-batch risk intervals and validation order statistics.')
