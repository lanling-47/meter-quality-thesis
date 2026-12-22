"""Additional rolling-origin sensitivity study. All scalers, label priors and heads refit by origin."""
import experiment as e
from experiment import *
from topology import features
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore',category=FutureWarning)
D=pd.concat([load('train'),load('validation')],ignore_index=True)
D['day']=D.sample_id.map(DATES)
days=sorted(D.day.unique())
assert D.groupby('batch_id').day.nunique().max()==1 and len(days)==28
def fold(n):
    tr=D[D.day.isin(days[:n])].copy().reset_index(drop=True)
    va=D[D.day.isin(days[n:n+5]) & D.eligible_single_cause_label.eq(1)].reset_index(drop=True)
    te=D[D.day.isin(days[n+5:n+10]) & D.eligible_single_cause_label.eq(1)].reset_index(drop=True)
    assert max(tr.day)<min(va.day) and max(va.day)<min(te.day)
    cfg=copy.deepcopy(CFG)
    cfg['scalers']={'x':v.fit_scaler(v.manufacture(tr,cfg)),'o':v.fit_scaler(tr[cfg['obs']].to_numpy())}
    cfg['train_counts']=tr.confirmed_cause_code[tr.eligible_single_cause_label.eq(1)].value_counts().reindex(v.CODES,fill_value=0).tolist()
    assert min(cfg['train_counts'])>0
    masks=[va.day.isin(g).to_numpy() for g in [days[n:n+2],days[n+2:n+3],days[n+3:n+5]]]
    return tr,cfg,va,masks,te
def fit(n,tag,s):
    e.WEIGHTS=HERE/f'origin{n}'
    e.WEIGHTS.mkdir(exist_ok=True)
    e.data=lambda exact: fold(n)[:4]
    return n,e.train_one(tag,s)
def score(n):
    tr,cfg,va,mask,te=fold(n)
    print(n,len(tr),sum(cfg['train_counts']),[m.sum() for m in mask],len(te),min(te.day),max(te.day))
    dx=tr[tr.eligible_single_cause_label.eq(1)]
    dl=dx[dx.confirmed_cause_code.isin(['LCD_CONTACT','LCD_DRIVER'])]
    head=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',random_state=17,max_iter=2000)).fit(features(dl,'joint'),dl.confirmed_cause_code.eq('LCD_DRIVER'))
    dav=pd.concat([va[mask[1]],te],ignore_index=True)
    x,o,_,y=v.tensors(dav,cfg)
    tx,to,_,ty=v.tensors(dx,cfg)
    nv=int(mask[1].sum())
    q=head.predict_proba(features(te,'joint'))[:,1]
    rows=[];out=[]
    for tag in TAGS[:4]+['RF']:
        ps=[]
        for s in v.SEEDS:
            if tag=='RF':
                clf=RandomForestClassifier(n_estimators=200,n_jobs=1,random_state=s).fit(np.c_[tx.numpy(),to.numpy()],ty.numpy())
                prob=clf.predict_proba(np.c_[x.numpy(),o.numpy()])
            else:
                pt=HERE/f'origin{n}'/f'{tag}_{s}.pt'
                assert v.digest(pt)==v.read(pt.with_suffix('.json'))['sha256']
                net=net_for(tag)
                net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True));net.eval()
                with torch.no_grad():prob=net(x,o)['probs_fused'].numpy()
            ps.append(prob)
        raw=np.mean(ps,axis=0)
        T=calibrate(raw[:nv],y.numpy()[:nv])
        p=temperature(raw[nv:],T).astype(float)
        for k in ['original','joint']:
            if k=='joint':p[:,[4,7]]=p[:,[4,7]].sum(1,keepdims=True)*np.c_[1-q,q]
            m,_,rank,cm=metrics(p,y.numpy()[nv:])
            rows.append(dict(days=n,train=len(tr),single=len(dx),valid=sum(mask[0]),temperature_n=nv,model=tag,head=k,T=T,**m))
            out.append(te[['sample_id','batch_id','confirmed_cause_code']].copy().assign(train_days=n,model=tag,head=k,rank=rank,**{'p_'+k0:p[:,j] for j,k0 in enumerate(v.CODES)}))
    pd.DataFrame(rows).to_csv(HERE/f'rolling{n}.csv',index=False)
    pd.concat(out).to_csv(HERE/f'rolling{n}_scores.csv',index=False)
    print(pd.DataFrame(rows)[['days','model','head','n','hits','macro_f1','nll']].to_string(index=False))
if __name__=='__main__':
    protocol=dict(origin=[13,18],seed=v.SEEDS,model=TAGS[:4]+['RF'],dates=days,selection='next two days, one day temperature, reserve two, score following five days. Refit train-only parameters incl display and priors.',script=v.digest(Path(__file__)),experiment=v.digest(HERE/'experiment.py'))
    v.save(HERE/'rolling_plan.json',protocol)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(fit,n,t,s) for n in [13,18] for t in TAGS[:4] for s in v.SEEDS]
        for f in as_completed(jobs):print(f.result(),flush=True)
    for n in [13,18]:score(n)
