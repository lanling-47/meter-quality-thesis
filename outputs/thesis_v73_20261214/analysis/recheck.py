"""Read-only post hoc audit. No fitting of diagnostic weights or change of samples.
Run tree_replay.py in its original environment first. Run this file in the repair environment.
"""
from pathlib import Path
import sys, os, json, hashlib, warnings
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'meter-quality-system/experiments/meter_display_repair_v73'))
import fit_repair as fr
from fit_repair import CFG, CODES, v, OUT, RUN, DATA, ABL, CTRL, WEIGHTS, SEEDS, read, save, digest, net_for
import numpy as np, pandas as pd, torch
from baselines_v7 import temperature, calibrate, metrics
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import expit
warnings.filterwarnings('ignore',category=FutureWarning)
BITS=np.array([[int(k!=0),k&1,(k>>1)&1,(k>>2)&1] for k in range(8)])
DOM=['any','metering','communication','display']
COLS=['p_'+c for c in CODES]
FIELDS=CFG['mfg']+CFG['obs']
def check(x,s):
    if not x: raise ValueError(s)
def csv(rows,name):
    pd.DataFrame(rows).to_csv(HERE/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def verify():
    for file,sha in read(DATA/'data_hashes.json').items():check(digest(DATA/file)==sha,file)
    check(CFG['hashes']==v.inputs_hash(DATA,RUN),'Input drift')
    for file,sha in LOCK['scripts'].items():check(digest(fr.HERE/file)==sha,file)
    for fam,field in [('neural','test_outputs'),('public','outputs')]:
        for file,sha in read(RUN/fam/'test_complete.json')[field].items():check(digest(RUN/fam/file)==sha,file)
    check(LOCK['dataset_hash']==digest(DATA/'production.csv') and LOCK['chosen_tag']=='debias' and LOCK['selected_conditional_heads']==['lcd'],'not the archived version')
    check(read(OUT/'train_protocol.json')['scalers']==digest(RUN/'neural/inputs.json'),'input scaling')
    check(len(FIELDS)==len(set(FIELDS))==48 and CFG['causes']==CODES,'contract')
LOCK=read(OUT/'replay/frozen.json')
H=read(OUT/'replay/conditional_heads.json')['lcd']
verify()
def numeric(d):
    check(list(d.columns)==FIELDS,'only input names')
    def norm(a,k):
        m,s=map(np.asarray,CFG['scalers'][k])
        z=(a-m)/s
        check(np.isfinite(z).all(),'invalid input')
        return torch.tensor(z,dtype=torch.float32)
    return norm(v.manufacture(d,CFG),'x'),norm(d[CFG['obs']].to_numpy(),'o')
def lcd(p,d):
    m=d.lcd_missing_segments.to_numpy(float)
    a=np.c_[m,np.log1p(m),np.maximum(m-6,0),np.maximum(6-m,0),m==6,m==7,
            d[['lcd_incoming_lot_margin_proxy','placement_offset_sim_mm','aoi_wetting_fraction_sim']].values]
    q=expit(((a-H['mean'])/H['scale'])@np.array(H['coef'][0])+H['intercept'][0])
    result=p.astype(float)
    mass=p[:,[4,7]].astype(float).sum(1)
    result[:,4]=mass*(1-q)
    result[:,7]=mass*q
    check(np.abs(result[:,[4,7]].sum(1)-mass).max()<1e-12,'display mass')
    check(np.array_equal(result[:,[0,1,2,3,5,6]],p[:,[0,1,2,3,5,6]]),'other scores')
    return result
def nets_for(tag):
    folder,stem=(CTRL,tag[5:]) if tag.startswith('ctrl_') else (ABL,tag) if tag.startswith('no_') else (WEIGHTS,tag)
    nets=[]; info=[]
    for s in SEEDS:
        path=folder/f'{stem}_{s}.pt'
        m=read(path.with_suffix('.json'))
        check(digest(path)==m['sha256'] and m['seed']==s and m['tag']==stem,'weights')
        net=net_for(tag)
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        net.eval()
        info.append(m)
        nets.append(net)
    return nets,info
@torch.inference_mode()
def predict(nets,d,risk=False):
    x,o=numeric(d)
    if risk:
        ys=[]
        for net in nets:
            a=torch.cat([net(t)['risk_logits'] for t in x.split(512)])
            b=net(x,o)['risk_logits']
            check(torch.allclose(a,b,atol=2e-5,rtol=1e-5),'risk reads inspection')
            ys.append(a.double().softmax(1).numpy())
        return np.mean(ys,0)
    results=[net(x,o) for net in nets]
    return {k:np.mean([r[k].numpy() for r in results],0) for k in ['probs_fused','u_obs','u_mfg','kappa','post_attn']}
def truth(d): return d.confirmed_cause_code.map(CODES.index).to_numpy()
def domain(d): return d[v.DOM].to_numpy().astype(int)@np.array([1,2,4])
def select(d):return d.loc[d.eligible_single_cause_label==1].reset_index(drop=True)
def matched(ref,d):
    check(ref.sample_id.is_unique and set(ref.sample_id)==set(d.sample_id),'not same subjects')
    t=ref.set_index('sample_id').loc[d.sample_id].reset_index()
    for k in ['batch_id','confirmed_cause_code']:
        if k in t.columns:check(np.array_equal(d[k],t[k]),'alignment '+k)
    return t[COLS].to_numpy()
def evaldiag(name,d,p):
    y=truth(d); j=domain(d)
    check(abs(p.sum(1)-1).max()<2e-6 and p.min()>=0,'probability')
    r,cl,rank,cm=metrics(p,y)
    ok=rank==1
    mask=np.isin(y,[4,7])
    pred=p.argmax(1)
    two=np.argsort(-p,axis=1,kind='stable')[:,:2]
    detail=dict(model=name,**r,second=int((rank<=2).sum()),third=int((rank<=3).sum()),sumrank=int(rank.sum()),
             capped2=int(np.minimum(2,rank).sum()),seven_f1=np.mean([c['f1'] for k,c in enumerate(cl) if k!=5]),
             lcd_hits=int(ok[mask].sum()),lcd_n=int(sum(mask)),lcd_two=int((rank[mask]<=2).sum()),
             lcd_domain=int(np.isin(pred[mask],[4,7]).sum()),lcd_pairs=int(np.isin(two[mask],[4,7]).all(1).sum()),
             lcd_ct=cl[4]['hits'],lcd_dr=cl[7]['hits'],display_symptom_n=int(sum((j&4)>0)),
             display_symptom_hits=int(ok[(j&4)>0].sum()),display_symptom_two=int((rank[(j&4)>0]<=2).sum()),
             rs_joint=cl[3]['hits'],rs_device=cl[6]['hits'],confusion47=int(cm[4,7]),confusion74=int(cm[7,4]))
    for m in [5,10,15,20]:
        i=np.floor(p.max(1)*m).astype(int).clip(max=m-1)
        detail[f'ece_{m}']=float(abs(np.bincount(i,weights=p.max(1)-ok)).sum()/len(p))
    return detail,cl,rank,cm
def align_trees(arch,sc,d):
    return {a:matched(arch[(arch.scenario==sc)&(arch.model==a)],d) for a in ['RandomForest','LightGBM']}
base={s:v.frame(DATA,s,CFG) for s in ['train','validation','test']}
source=pd.read_csv(DATA/'source_mapping.csv')
for col in ['sample_id','batch_id','source_date','source_window_id','source_ct','source_background_meter','source_crystal']:
    check(source.groupby(col).split.nunique().max()==1,col)
check(read(DATA/'feedback/feedback_manifest.json')['windows_sha256']==digest(DATA/'feedback/feedback_windows.jsonl'),'window drift')
train,val,test=[select(d) for d in base.values()]
date=source.set_index('sample_id').source_date
evidence=pd.read_csv(DATA/'production.csv')
csv(pd.crosstab(evidence.split,evidence.confirmation_status).reset_index(),'evidence')
csv(pd.crosstab(domain(train),truth(train)).reset_index(),'domain_train')
csv(pd.crosstab(domain(test),truth(test)).reset_index(),'domain_test')
# Symptom combination frequencies, smoothed over eight classes, not fitted to test.
lookup=np.ones((8,8))
np.add.at(lookup,(domain(train),truth(train)),1.)
lookup/=lookup.sum(1,keepdims=True)
# Derive the exact rule features solely from the 12 first measurements.
def frequency(d):
    m=np.any(abs(d[CFG['obs'][:10]].values)>np.array([1.5,1.5]+[1]*8),axis=1)
    j=m.astype(int)+2*(d.comm_failures.values>10)+4*(d.lcd_missing_segments.values>0)
    check(np.array_equal(j,domain(d)),'domain from observations')
    return lookup[j]
trees=pd.read_csv(HERE/'tree_replay.csv')
tables=[]; classes=[]; cases=[]; matrices=[]; meta=[]; extra=[]; risklist=[]
probs={'validation':{},'test':{}}
risk_pred={}
for s,d in [('validation',val),('test',test)]:
    probs[s]['Frequency']=frequency(d)
    for group in ['neural','public']:
        ref=pd.read_csv(RUN/group/f'{s}_predictions.csv')
        for (inp,name),rows in ref.groupby(['inputs','algorithm'],sort=False):
            key=('old_' if group=='neural' else ('obs_' if inp=='observations' else ''))+name
            probs[s][key]=matched(rows,d)
tags=['ctrl_base','ctrl_full','no_input_norm','no_input_or_output_norm','ssl','full','debias']
for tag in tags:
    nets,infos=nets_for(tag)
    vp=predict(nets,val[FIELDS])['probs_fused']
    t=calibrate(vp,truth(val))
    if tag=='debias':
        check(abs(t-LOCK['temperature'])<1e-4,'T drift')
        t=LOCK['temperature']
    meta.append(dict(tag=tag,epochs=','.join(str(m['selected_epoch']) for m in infos),params=infos[0]['parameters'],temperature=t))
    for s,d in [('validation',val),('test',test)]:
        z=predict(nets,d[FIELDS])
        p=temperature(z['probs_fused'],t)
        probs[s][tag]=p
        if tag=='debias':
            probs[s]['Hybrid']=lcd(p,d[FIELDS])
            if s=='test':
                old=matched(pd.read_csv(OUT/'replay/test_predictions.csv'),test)
                delta=float(abs(old-probs[s]['Hybrid']).max())
                check(delta<1e-6,'reproduction drift')
                check(np.array_equal(old.argmax(1),probs[s]['Hybrid'].argmax(1)),'predictions')
                probs[s]['Hybrid']=old
                x=pd.DataFrame(z['post_attn'],columns=list(CFG['groups']))
                x['domain']=domain(d)
                for k in ['u_mfg','u_obs','kappa']:x[k]=z[k]
                csv(x.groupby('domain').mean().assign(n=x.groupby('domain').size()).reset_index(),'attention')
    if tag in ('ctrl_full','debias'):
        pv=predict(nets,base['validation'][FIELDS],True)
        tr=calibrate(pv,domain(base['validation']))
        p0=predict(nets,base['test'][FIELDS],True)
        risk_pred[tag]=temperature(p0,tr)@BITS
        meta[-1]['risk_temperature']=tr
csv(meta,'checkpoints')
for s,methods in probs.items():
    d=val if s=='validation' else test
    for k,p in methods.items():
        r,cl,rank,cm=evaldiag(k,d,p)
        tables.append(dict(split=s,**r))
        for i,c in enumerate(cl):
            classes.append(dict(split=s,model=k,cause=CODES[i],**c))
            matrices.append(dict(split=s,model=k,truth=CODES[i],**dict(zip(CODES,cm[i].tolist()))))
        a=d[['sample_id','batch_id','confirmed_cause_code']].copy()
        a[COLS]=p
        cases.append(a.assign(split=s,model=k,domain=domain(d),rank=rank,prediction=np.array(CODES)[p.argmax(1)],source_date=d.sample_id.map(date)))
csv(tables,'metrics');csv(classes,'classes');csv(matrices,'confusion');csv(pd.concat(cases),'predictions')
print('Reproduced selected configuration. Max absolute difference',delta,flush=True)

# Matched cluster resampling and leave-one-day-out. Input probabilities never change.
y=truth(test)
bix=pd.factorize(test.batch_id)[0]
K=bix.max()+1
check(K==90,'cluster mismatch')
rg=np.random.default_rng(20261214)
counts=np.stack([np.bincount(rg.integers(0,K,K),minlength=K)[bix] for _ in range(2000)])
dvec=test.sample_id.map(date)
days=sorted(dvec.unique())
def raw_measures(p):
    pred=p.argmax(1)
    true_prob=p[np.arange(len(p)),y]
    hit=(pred==y).astype(float)
    risk=-np.log(true_prob.clip(1e-12))
    br=np.square(p-np.eye(8)[y]).sum(1)
    order=np.argsort(-p,axis=1,kind='stable')
    rank=(order==y[:,None]).argmax(1)+1
    return np.stack([hit,(rank<=2).astype(float),risk,br,rank],1),pred
def weighted(p,w):
    a,b=raw_measures(p)
    means=w@a/w.sum(1)[:,None]
    ar=np.eye(8)
    denom=w@(ar[b]+ar[y])
    both=w@(ar[b]*ar[y])
    f1=(2*both/np.maximum(denom,1.)).mean(1)
    return np.c_[means,f1]
paired=[];daily=[]
for name in ['Frequency','obs_LightGBM','RandomForest','LightGBM','debias','ctrl_full','full','old_Deep-Trans-EDL + PLL']:
    p=probs['test']['Hybrid'];q=probs['test'][name]
    d=weighted(p,counts)-weighted(q,counts)
    g=weighted(p,np.ones((1,len(p))))-weighted(q,np.ones((1,len(q))))
    new,ref=p.argmax(1)==y,q.argmax(1)==y
    for i,k in enumerate(['Top1','Top2','NLL','Brier','MeanRank','MacroF1']):
        a,b=np.quantile(d[:,i],[.025,.975])
        paired.append(dict(baseline=name,metric=k,corrected=int((new&~ref).sum()),lost=int((~new&ref).sum()),
            delta=g[0,i],low=a,high=b))
    for day in days:
        idx=(dvec!=day).values
        daydiff=weighted(p,idx[None,:])-weighted(q,idx[None,:])
        daily.append(dict(baseline=name,omitted=day,n=int(idx.sum()),top1=daydiff[0,0],NLL=daydiff[0,2],
            MacroF1=daydiff[0,5],hits_on_day=int(new[~idx].sum()),ref_hits=int(ref[~idx].sum())))
csv(paired,'paired_bootstrap');csv(daily,'leave_date_out')
# Frozen pre-inspection calls. Existing regression on 38 manufacturing features.
root=base['test']
j=domain(root)
rfile=pd.read_csv(RUN/'neural/test_risk_predictions.csv')
for key,name in [('logistic','Logistic regression, X only'),('train_rate','Training prevalence'),('light','SG-EDL-DualNet')]:
    a=rfile[rfile.model==name].set_index('sample_id').loc[root.sample_id]
    q=a[['p_'+k for k in DOM]].values
    check(np.array_equal(a[['y_'+k for k in DOM]].values,BITS[j]),'risk alignment')
    risk_pred[key]=q
groups=[];rp=[]
for name,q in risk_pred.items():
    t=root[['sample_id','batch_id']].copy().assign(model=name)
    for k,label in enumerate(DOM):
        y0=BITS[j,k]
        p=q[:,k]
        t['p_'+label]=p;t['y_'+label]=y0
        g=np.argsort(p,kind='stable')
        c=np.mean((y0-p)**2)
        const=np.mean((y0-risk_pred['train_rate'][:,k])**2)
        line=dict(model=name,target=label,total=len(p),events=int(y0.sum()),p_mean=p.mean(),auc=roc_auc_score(y0,p),
            ap=average_precision_score(y0,p),brier=c,constant=const,skill=1-c/const)
        if name!='train_rate':
            for group,ii in enumerate(np.array_split(g,5),1):
                groups.append(dict(model=name,target=label,quintile=group,n=len(ii),hits=int(y0[ii].sum()),
                                    observed=float(y0[ii].mean()),predicted=float(p[ii].mean())))
            line.update(capture=y0[g[-500:]].sum()/y0.sum(),selected=y0[g[-500:]].sum(),pos_rate=y0[g[-500:]].mean())
        risklist.append(line)
    rp.append(t)
csv(pd.concat(rp),'risk_predictions');csv(risklist,'risk_metrics');csv(groups,'risk_groups')
# Existing five repeated draws, holding the 125 feedback windows fixed.
stress=[];same=[];sp=[]
for sc in ('standard','threshold_low','threshold_high','alternative_topology'):
    f=(RUN/'stress' if sc=='standard' else RUN/'sensitivity'/sc)
    m=read(f/'manifest.json')
    check(digest(f/'replicas.csv')==(m['hashes']['replicas.csv'] if sc=='standard' else m['replicas_sha256']),'sensitivity input')
    data=pd.read_csv(f/'replicas.csv')
    check(len(data)==12500 and data.sample_id.is_unique and data.batch_id.nunique()==125,'stress subjects')
    if sc=='standard':slots=data
    else:
        check(np.array_equal(slots.sample_id,data.sample_id) and np.allclose(slots[FIELDS[:-1]],data[FIELDS[:-1]],atol=1e-10,rtol=1e-10),'unpaired draws')
    d=select(data)
    z=predict(nets,d[FIELDS])
    p=temperature(z['probs_fused'],LOCK['temperature'])
    methods=align_trees(trees,sc,d)
    methods.update(Frequency=frequency(d),debias=p,Hybrid=lcd(p,d[FIELDS]))
    for key,prob in methods.items():
        r,cl,rank,cm=evaldiag(key,d,prob)
        stress.append(dict(scenario=sc,replica=0,**r))
        sp.append(d[['sample_id','batch_id','replica','confirmed_cause_code']].copy().assign(scenario=sc,model=key,rank=rank,
                  prediction=np.array(CODES)[prob.argmax(1)]))
        for i in range(1,6):
            sel=d.replica.values==i
            stress.append(dict(scenario=sc,replica=i,**evaldiag(key,d[sel],prob[sel])[0]))
sfull=pd.concat(sp)
for name,rows in sfull.groupby('model'):
    for sc,g in rows.groupby('scenario'):
        if sc=='standard':continue
        a=rows[rows.scenario=='standard'].merge(g,on=['sample_id','batch_id','confirmed_cause_code'],validate='one_to_one')
        for k in [4,7]:
            b=a[a.confirmed_cause_code==CODES[k]]
            same.append(dict(model=name,scenario=sc,cause=CODES[k],n=len(b),hits_reference=int(sum(b.rank_x==1)),hits_sensitivity=int(sum(b.rank_y==1)),
                         covered_reference=int(sum(b.rank_x<=2)),covered_sensitivity=int(sum(b.rank_y<=2))))
csv(same,'sensitivity_common');csv(stress,'sensitivity');csv(sfull,'sensitivity_ranks')
# Conditioned on label class versus observable symptom. Audit stage, never a model input.
summary=[]
for s,d in base.items():
    obs=domain(d)
    for flag in (1,2,4,7):
        sel=(obs&flag)>0
        summary.append(dict(split=s,flag=flag,observed=int(sel.sum()),eligible=int(sum(sel&d.eligible_single_cause_label.eq(1))),
            number_multidomain=int(sum(sel&np.isin(obs,[3,5,6,7])))))
csv(summary,'eligibility')
# Paired change list and display-specific inspection order.
df=pd.concat(cases)
j0=df[(df.model=='Hybrid')&(df.split=='test')].copy()
j0=j0.merge(test[['sample_id','comm_failures','lcd_missing_segments','lcd_incoming_lot_margin_proxy','rs485_incoming_lot_margin_proxy']],on='sample_id',validate='one_to_one')
for key in ['debias','Frequency','RandomForest','LightGBM']:
    a=df[(df.model==key)&(df.split=='test')][['sample_id','prediction','rank']]
    j0=j0.merge(a.rename(columns={'prediction':'pred_'+key,'rank':'rank_'+key}),on='sample_id',validate='one_to_one')
csv(j0,'case_matches')
# Compare confidence bin counts and empirical hit rates.
bins=[]
for name in ['Hybrid','debias','RandomForest','LightGBM']:
    p=probs['test'][name]
    for i in range(10):
        m=np.minimum(9,np.floor(10*p.max(1)))==i
        if m.any():bins.append(dict(model=name,bin=i,n=int(m.sum()),confidence=float(p[m].max(1).mean()),hits=int((p[m].argmax(1)==y[m]).sum()),accuracy=float((p[m].argmax(1)==y[m]).mean())))
csv(bins,'calibration')
save(HERE/'audit.json',dict(production=LOCK['dataset_hash'],plan=digest(HERE/'protocol.md'),code=digest(Path(__file__)),
    max_probability_difference=delta,primary='Hybrid',frozen=digest(OUT/'replay/frozen.json'),params=digest(OUT/'replay/conditional_heads.json'),
    paired_groups=int(K),repeats=2000,seed=20261214,dates=days,test_counts=[int((y==k).sum()) for k in range(8)],
    public_code=digest(HERE/'tree_replay.py'),results={p.name:digest(p) for p in HERE.glob('*.csv') if not p.name.startswith('extra_')}))
print('completed',len(stress),'sensitivity rows and',len(paired),'paired contrasts')

