"""Validation freeze and one internal replay on the v7 internal test split."""
import argparse, math
from pathlib import Path
from train_v7 import (DATA,RUN,SEEDS,TAGS,NAMES,CODES,read,save,digest,inputs_hash,
                      frame,tensors,network,check)
from baselines_v7 import metrics,temperature,calibrate,nll
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import expit
from threadpoolctl import threadpool_limits

DOMAINS=['any','metering','communication','display']
BITS=np.array([[int(k!=0),k&1,(k>>1)&1,(k>>2)&1] for k in range(8)])
LEVELS=[.90,.95,.98]

def csv(rows,path):
    pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig')

def risk_reference(data,cfg):
    train=frame(data,'train',cfg)
    x,_,j,_=tensors(train,cfg)
    y=BITS[j.numpy()]
    refs=[]
    for col in y.T:
        model=LogisticRegression(C=1.,max_iter=2000).fit(x.numpy(),col)
        refs.append(dict(rate=float(col.mean()),w=model.coef_[0].tolist(),b=float(model.intercept_[0])))
    return refs

def risk_table(d,x,j,refs,results,root,split):
    truth=BITS[j]
    results['Logistic regression, X only']=np.stack([expit(x@np.array(k['w'])+k['b']) for k in refs],axis=1)
    results['Training prevalence']=np.tile([k['rate'] for k in refs],(len(x),1))
    rows=[]
    pp=[]
    for name,p in results.items():
        check(p.shape==truth.shape and np.isfinite(p).all(),'risk probability error')
        cols=d[['sample_id','batch_id']].copy()
        cols['model']=name
        for k,domain in enumerate(DOMAINS):
            t=truth[:,k]
            prob=p[:,k]
            cols['y_'+domain]=t
            cols['p_'+domain]=prob
            brier=((t-prob)**2).mean()
            const=((t-refs[k]['rate'])**2).mean()
            rows.append(dict(model=name,domain=domain,n=len(d),events=int(t.sum()),prevalence=t.mean(),
                      mean_probability=prob.mean(),auc=roc_auc_score(t,prob),ap=average_precision_score(t,prob),
                      brier=brier,constant_brier=const,brier_skill=1-brier/const))
        pp.append(cols)
    csv(rows,root/f'{split}_risk.csv')
    csv(pd.concat(pp),root/f'{split}_risk_predictions.csv')

@torch.inference_mode()
def ensemble(tag,cfg,root,x,o,y,split):
    keep=y>=0
    data=[]
    for seed in SEEDS:
        name=f'{tag}_{seed}'
        info=read(root/(name+'.json'))
        path=root/(name+'.pt')
        check(info['sha256']==digest(path) and info['tag']==tag and info['seed']==seed,'weight digest or metadata')
        net=network(tag,cfg)
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        net.eval()
        # Separate call with no inspection input, for all units (including passes).
        r=torch.cat([net(v)['risk_logits'] for v in x.split(512)],0)
        out=net(x[keep],o[keep])
        check(torch.allclose(r[keep],out['risk_logits'],atol=2e-5,rtol=1e-5),'inspection leakage')
        grab={k:out[k].double().numpy() for k in ['probs_fused','u_mfg','u_obs','u_fused','kappa','post_attn']}
        grab['risk']=r.double().softmax(1).numpy()
        if split=='validation':
            score=metrics(grab['probs_fused'],y[keep].numpy())[0]['score']
            check(abs(score-info['score'])<1e-8,'reloaded validation score differs')
        data.append(grab)
    return {k:np.mean([seed[k] for seed in data],axis=0) for k in data[0]}

def run(stage,data,run):
    val=stage=='freeze'
    split='validation' if val else 'test'
    root=run/'neural'
    lock=root/'frozen.json'
    cfg=read(root/'inputs.json')
    check(inputs_hash(data,run)==cfg['hashes'],'training code or source changed')
    check(not (root/'test_complete.json').exists(),'test already complete')
    check(lock.exists()!=val,'run freeze only once before test')
    attachments=[root/'inputs.json',Path(__file__),Path(__file__).with_name('baselines_v7.py')]
    attachments.extend(root/f'{t}_{s}.json' for t in TAGS for s in SEEDS)
    hashes={str(f.parent.name)+'/'+f.name:digest(f) for f in attachments}
    if val:
        frozen=dict(hashes=hashes,reference=risk_reference(data,cfg),settings={},test_used=False)
    else:
        frozen=read(lock)
        check(frozen['hashes']==hashes,'pre-test artifacts changed')
    base=frame(data,split,cfg)
    x,o,joint,labels=tensors(base,cfg)
    sel=labels.numpy()>=0
    y=labels.numpy()[sel]
    j=joint.numpy()
    rows,per,conf,preds,lacs,domains,risk,raw_risk=[],[],[],[],[],[],{},[]
    for tag in TAGS:
        name=NAMES[tag]
        budget='common'
        ident=dict(budget=budget,inputs='fused',algorithm=name,dimensions=48)
        result=ensemble(tag,cfg,root,x,o,labels,split)
        raw=result['probs_fused']
        check(np.isfinite(raw).all() and np.allclose(raw.sum(1),1),'diagnosis probabilities')
        belief=raw-result['u_fused'][:,None]/8
        check(belief.min()>=-1e-7 and np.allclose(belief.sum(1),1-result['u_fused'],atol=3e-7),'belief scores')
        belief=belief.clip(0)
        if val:
            setting=dict(temperature=calibrate(raw,y),risk_temperature=calibrate(result['risk'],j),
                         epochs=[read(root/f'{tag}_{s}.json')['selected_epoch'] for s in SEEDS],
                         parameters=read(root/f'{tag}_17.json')['parameters'],thresholds={})
            for target in LEVELS:
                # Match historical non-empty belief LAC, including the 'higher' quantile.
                q=min(1.,math.ceil((len(y)+1)*target)/len(y))
                setting['thresholds'][str(target)]=float(1-np.quantile(1-belief[np.arange(len(y)),y],q,method='higher'))
            frozen['settings'][tag]=setting
        s=frozen['settings'][tag]
        p=temperature(raw,s['temperature'])
        joint_p=temperature(result['risk'],s['risk_temperature'])
        risk[name]=joint_p@BITS
        raw_risk.append(dict(model=name,n=len(j),raw_joint_nll=nll(result['risk'],j),joint_nll=nll(joint_p,j),
                             temperature=s['risk_temperature'],accuracy=(joint_p.argmax(1)==j).mean()))
        overall,byclass,rank,cm=metrics(p,y)
        rows.append(dict(**ident,**overall,temperature=s['temperature'],raw_nll=nll(raw,y)))
        per.extend(dict(**ident,cause=c,**byclass[i]) for i,c in enumerate(CODES))
        conf.extend(dict(**ident,truth=c,**dict(zip(CODES,cm[i]))) for i,c in enumerate(CODES))
        pred=base.loc[sel,['sample_id','batch_id','confirmed_cause_code']].assign(**ident,
                domain=j[sel],prediction=np.array(CODES)[p.argmax(1)],rank=rank,
                **{k:result[k] for k in ['u_obs','u_mfg','u_fused','kappa']},
                **{'att_'+k:result['post_attn'][:,i] for i,k in enumerate(cfg['groups'])},
                **{'p_'+c:p[:,i] for i,c in enumerate(CODES)},**{'raw_'+c:raw[:,i] for i,c in enumerate(CODES)})
        for code,group in pred.groupby('domain'):
            domains.append(dict(model=name,domain=code,n=len(group),**group.filter(regex='^(u_|att_|kappa)').mean().to_dict()))
        for target in LEVELS:
            threshold=s['thresholds'][str(target)]
            mask=belief>=threshold
            empty=~mask.any(1)
            mask[empty,belief[empty].argmax(1)]=True
            sizes=mask.sum(1)
            hit=mask[np.arange(len(y)),y]
            lacs.append(dict(model=name,nominal=target,threshold=threshold,n=len(y),covered=int(hit.sum()),
                             observed=hit.mean(),size=sizes.mean(),fallback=int(empty.sum()),singleton=int((sizes==1).sum())))
            pred['lac_'+str(round(target*100))]=[';'.join(CODES[k] for k in order if accept[k])
                        for accept,order in zip(mask,np.argsort(-p,axis=1,kind='stable'))]
        preds.append(pred)
    risk_table(base,x.numpy(),j,frozen['reference'],risk,root,split)
    for key,table in dict(metrics=rows,per_class=per,confusion=conf,predictions=pd.concat(preds),lac=lacs,
                          joint=raw_risk,domains=domains).items():
        csv(table,root/f'{split}_{key}.csv')
    df=pd.DataFrame(rows)
    print(split,df[['algorithm','hits','n','macro_f1','score','comm_device_hits','display_driver_hits']].round(5).to_string(index=False))
    if val:
        def choose(t):
            r=t.iloc[int(t.score.argmax())]
            return dict(model=r.algorithm,inputs=r.inputs,validation_score=float(r.score))
        neural=df[df.budget=='common']
        frozen['selected']={'deep':choose(neural[neural.algorithm.str.startswith('Deep')]),
                            'neural':choose(neural)}
        print('Validation selection:',frozen['selected'])
        save(lock,frozen)
    else:
        save(root/'test_complete.json',dict(frozen_models_sha256=digest(lock),
             test_outputs={p.name:digest(p) for p in root.glob('test_*.csv')}))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['freeze','test'])
    a.add_argument('--data',type=Path,default=DATA)
    a.add_argument('--run',type=Path,default=RUN)
    opt=a.parse_args()
    with threadpool_limits(limits=2):
        run(opt.stage,opt.data,opt.run)
