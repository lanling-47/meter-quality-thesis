"""Score all planned groups and report validation-separated exploratory thresholds."""
from experiment import *
from topology import fitheads,rerank
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore',category=FutureWarning)
sys.path.append(str(ROOT/'.cache/ugpl-lgb'))
from lightgbm import LGBMClassifier
def model(tag,s):
    if tag=='LR':return LogisticRegression(C=1.,max_iter=1500,random_state=s)
    if tag=='MLP':return MLPClassifier(hidden_layer_sizes=(64,32),batch_size=64,max_iter=500,learning_rate_init=.003,random_state=s)
    if tag=='RF':return RandomForestClassifier(n_estimators=200,min_samples_leaf=1,random_state=s,n_jobs=1)
    if tag=='LGB':return LGBMClassifier(n_estimators=60,num_leaves=7,min_child_samples=10,colsample_bytree=.9,learning_rate=.05,n_jobs=1,random_state=s,verbosity=-1)
def pred(tag):
    exact=tag=='exact' or tag not in TAGS
    train,cfg,val,mask=data(exact)
    x,o,_,y=v.tensors(train,cfg)
    te=load('test',True)
    assert set(te.batch_id).isdisjoint(set(train.batch_id)|set(val.batch_id))
    d=pd.concat([val,te],ignore_index=True)
    xt,ot,_,yt=v.tensors(d,cfg)
    ps=[];epochs=[]
    for s in v.SEEDS:
        if tag in TAGS:
            pt=WEIGHTS/f'{tag}_{s}.pt';meta=v.read(pt.with_suffix('.json'))
            assert meta['sha256']==v.digest(pt)
            net=net_for(tag)
            net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True))
            net.eval()
            with torch.no_grad():p=net(xt,ot)['probs_fused'].numpy()
            epochs.append(meta['epoch'])
        else:
            est=model(tag,s)
            est.fit(np.c_[x.numpy(),o.numpy()],y.numpy())
            p=est.predict_proba(np.c_[xt.numpy(),ot.numpy()])
            assert np.array_equal(est.classes_,np.arange(8))
        ps.append(p)
    raw=np.mean(ps,axis=0)
    yt=yt.numpy()
    T=calibrate(raw[:197][mask[1]],yt[:197][mask[1]])
    return d,yt,temperature(raw,T),mask,T,epochs
heads=fitheads()
rows=[];lac=[];out=[];measures={}
for tag in TAGS+['LR','MLP','RF','LGB']:
    d,y,p,mask,T,epochs=pred(tag)
    for k in ['original','joint']:
        pp=rerank(p,d,heads,k)
        test=pp[197:];yt=y[197:]
        assert len(test)==189
        m,_,rank,cm=metrics(test,yt)
        rows.append(dict(model=tag,head=k,T=T,epochs='/'.join(map(str,epochs)),two=int(sum(rank<=2)),**m))
        out.append(d.iloc[197:][['sample_id','batch_id','confirmed_cause_code']].reset_index(drop=True).assign(model=tag,head=k,rank=rank,**{'p_'+k0:test[:,j] for j,k0 in enumerate(v.CODES)}))
        measures[tag,k]=np.c_[rank==1,-np.log(test[np.arange(len(yt)),yt].clip(1e-12))]
        prob=pp[:197][mask[2]];truth=y[:197][mask[2]]
        sc=np.sort(1-prob[np.arange(len(truth)),truth])
        for target in [.9,.95,.98]:
            idx=int(np.ceil((len(sc)+1)*target))
            t=sc[idx-1] if idx<=len(sc) else np.inf
            chosen=1-test<=t
            chosen[np.arange(len(yt)),test.argmax(1)]=True
            lac.append(dict(model=tag,head=k,target=target,index=idx,q=t,hit=chosen[np.arange(len(yt)),yt].sum(),items=chosen.sum()))
pd.DataFrame(rows).to_csv(HERE/'supplement_metrics.csv',index=False)
pd.DataFrame(lac).to_csv(HERE/'calibration_split.csv',index=False)
pd.concat(out).to_csv(HERE/'supplement_predictions.csv',index=False)
print(pd.DataFrame(rows).query("head=='original' or model=='sym_ds'")[['model','head','T','epochs','hits','two','macro_f1','nll','brier']].to_string(index=False))
print(pd.DataFrame(lac).query("head=='joint' and model=='sym_ds'"))
def effects(ids,a):
    batches,bi=np.unique(ids,return_inverse=True)
    K=len(batches)
    rng=np.random.default_rng(20261215)
    w=np.stack([np.bincount(rng.integers(0,K,K),minlength=K)[bi] for _ in range(2000)])
    return np.vstack([a.mean(0),np.percentile(w@a/w.sum(1,keepdims=True),[2.5,97.5],axis=0)]).round(6).tolist()
e={}
for head in ['original','joint']:
    fa,fd,sa,sd=[measures[k,head] for k in TAGS[:4]]
    for key,diff in [('query_avg',sa-fa),('query_ds',sd-fd),('DS_fixed',fd-fa),('DS_sym',sd-sa),('interaction',(sd-fd)-(sa-fa)),('ssl',measures['ssl',head]-measures['direct',head]),('pll',measures['pll',head]-measures['direct',head])]:
        e[head+'_'+key]=effects(d.batch_id.values[197:],diff)
a=pd.read_csv(HERE/'head_case_ranks.csv')
a=a[a.scenario=='alternative_topology'].pivot(index=['batch_id','sample_id','confirmed_cause_code'],columns='features',values='rank').reset_index()
diff=a.topology.eq(1).astype(int)-a.stale.eq(1).astype(int)
e['topology_alternate']=effects(a.batch_id,diff.to_numpy()[:,None])
print('Changed:',int(sum(diff==1)),int(sum(diff==-1)), 'batches',a.batch_id.nunique())
print(e);v.save(HERE/'effects.json',e)
