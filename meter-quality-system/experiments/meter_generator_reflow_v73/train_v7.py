"""Frozen v7.3.0 retraining. No test rows are loaded during model fitting."""
from pathlib import Path
import argparse, copy, hashlib, json, os, time
from concurrent.futures import ProcessPoolExecutor
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import f1_score
from deep_v7 import DeepSymptomGuidedTransformerNet
from evidence_v7 import SymptomGuidedEvidentialDualTaskNet, compute_sg_edl_total_loss

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'outputs'
DATA=OUT/'meter_samples_reflow_v73_20261214'
RUN=OUT/'meter_display_v73_20261214'
SEEDS=(17,43,101)
TAGS=('sg','base','ssl','full','pll')
NAMES=dict(sg='SG-EDL-DualNet',base='Deep-Trans-EDL',ssl='Deep-Trans-EDL + SSL',
           full='Deep-Trans-EDL + SSL + PLL',pll='Deep-Trans-EDL + PLL')
DOM=['y_metering_fail','y_communication_fail','y_display_fail']
CODES=['CT_CALIBRATION','SAMPLING_SOLDER','PCB_RESIDUE','RS485_JOINT','LCD_CONTACT','POWER_SUPPLY','RS485_DEVICE','LCD_DRIVER']
MASK=[[0,1,2,5],[3,5,6],[4,5,7]]
torch.set_num_threads(2)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check(status,msg):
    if not status:
        raise ValueError(msg)

def layout(c):
    mf,ob=c['manufacturing_features'],c['diagnosis_observations']
    wl=c['model_input_whitelist']
    check(c['causes']==CODES and c['oracle_training_allowed'] is False,'cause order or oracle policy')
    check((len(mf),len(ob),len(set(mf+ob)))==(36,12,48),'dimensions')
    check(wl==dict(preinspection_risk=mf,posttest_diagnosis_common_budget=mf+ob),'whitelist')
    check(not set(mf+ob).intersection(c['forbidden_inputs']+c['model_input_exclusions']),'input leakage')
    cols=mf+['amp_max','amp_mean']
    groups={
        'thermal':[k for k in mf if k.startswith('reflow_point_')]+['conveyor_scenario_cm_min','solder_paste_lot_activity_proxy'],
        'ct':[k for k in mf if k.startswith('ct_')]+['amp_max','amp_mean'],
        'calibration':[k for k in mf if k.startswith(('gain_compensation_','phase_compensation_','reference_ct_'))],
        'cleanliness':['cleaning_ionic_measurement_sim_ug_cm2'],
        'assembly':['placement_offset_sim_mm','aoi_wetting_fraction_sim'],
        'incoming':[k for k in mf if k.endswith('_incoming_lot_margin_proxy')]}
    check(sorted(sum(groups.values(),[]))==sorted(cols),'all 38 columns must be used exactly once')
    return dict(mfg=mf,obs=ob,causes=CODES,group_names=groups,
                groups={k:[cols.index(n) for n in v] for k,v in groups.items()})

def frame(data,split,cfg):
    key=pd.read_csv(data/'production.csv',usecols=['split'])
    skip=np.flatnonzero(key.split.to_numpy()!=split)+1
    cols=['sample_id','batch_id','split','eligible_single_cause_label','confirmed_cause_code']+DOM+cfg['mfg']+cfg['obs']
    d=pd.read_csv(data/'production.csv',skiprows=skip,usecols=cols)
    check(d.split.eq(split).all() and len(d)==(10000 if split=='train' else 2500),'wrong data split')
    return d

def manufacture(d,cfg):
    x=d[cfg['mfg']]
    keys=[f'ct_{side}_{current}_' for side in ['up','down'] for current in ['005','020','100']]
    r=x[[k+'ratio_sim_pct' for k in keys]].to_numpy()+(x.gain_compensation_increment_sim_pct-x.reference_ct_ratio_pct).to_numpy()[:,None]
    p=x[[k+'phase_sim_arcmin' for k in keys]].to_numpy()+(x.phase_compensation_increment_sim_arcmin-x.reference_ct_phase_arcmin).to_numpy()[:,None]
    a=np.abs(np.c_[r,r-100*np.sqrt(3)*np.pi*p/10800])
    return np.c_[x.to_numpy(),a.max(1),a.mean(1)]

def fit_scaler(x):
    sd=x.std(0)
    return [x.mean(0).tolist(),np.where(sd<1e-8,1.,sd).tolist()]

def tensors(d,cfg):
    def norm(a,key):
        mu,sd=map(np.asarray,cfg['scalers'][key])
        z=(a-mu)/sd
        check(np.isfinite(z).all(),'nonfinite model inputs')
        return torch.tensor(z,dtype=torch.float32)
    x=norm(manufacture(d,cfg),'x')
    o=norm(d[cfg['obs']].to_numpy(),'o')
    j=torch.tensor(d[DOM].to_numpy() @ np.array([1,2,4]),dtype=torch.long)
    exact=d.eligible_single_cause_label.eq(1)
    y=torch.full_like(j,-1)
    y[torch.tensor(exact.to_numpy())]=torch.tensor(d.loc[exact,'confirmed_cause_code'].map(CODES.index).to_numpy(dtype=np.int64),dtype=torch.long)
    check((j[y>=0]>0).all(),'diagnosis on passing units')
    return x,o,j,y

def pll_mask(j,y):
    # This function is called exclusively on the training data.
    m=torch.zeros(len(j),8)
    for k,allowed in enumerate(MASK):
        for c in allowed:
            m[((j & (1<<k))>0)&(y<0),c]=1.
    check(torch.equal(m.any(1),(j>0)&(y<0)),'partial mask')
    return m

def inputs_hash(data,run):
    return {f.name:digest(f) for f in [data/'production.csv',data/'model_contract.json',
            data/'effective_protocol.json',run/'plan.json',HERE/'train_v7.py',HERE/'deep_v7.py',HERE/'evidence_v7.py']}

def prepare(data,run):
    plan=read(run/'plan.json')
    audit=read(run/'check/audit_report.json')
    check(audit['passed'] and not audit['smoke'] and audit['version']==plan['source'],'data audit')
    cfg=layout(read(data/'model_contract.json'))
    cfg['hashes']=inputs_hash(data,run)
    for name in ['production.csv']:
        check(read(data/'data_hashes.json')[name]==cfg['hashes'][name],'dataset change')
    check(plan['seeds']==list(SEEDS),'seed protocol')
    d=frame(data,'train',cfg)
    cfg['scalers']={'x':fit_scaler(manufacture(d,cfg)),'o':fit_scaler(d[cfg['obs']].to_numpy())}
    x,o,j,y=tensors(d,cfg)
    cfg['train_counts']=torch.bincount(y[y>=0],minlength=8).tolist()
    cfg['risk_counts']=torch.bincount(j,minlength=8).tolist()
    cfg['partial_count']=int(pll_mask(j,y).any(1).sum())
    check(min(cfg['train_counts'])>0,'missing training class')
    cfg.update(versions={'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__},
               seeds=list(SEEDS),names=NAMES,domain_mask=MASK)
    path=run/'neural'
    path.mkdir(exist_ok=True)
    if (path/'inputs.json').exists():
        check(read(path/'inputs.json')==cfg,'input or implementation changed. Use a new run directory.')
    else:
        save(path/'inputs.json',cfg)
    return cfg

def network(tag,cfg):
    if tag=='sg':
        return SymptomGuidedEvidentialDualTaskNet(group_indices=cfg['groups'])
    return DeepSymptomGuidedTransformerNet(cfg['groups'],obs_dim=12)

def pretrain(net,x,j,plan):
    head=nn.Linear(32,x.shape[1])
    opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=plan['lr']['pretrain'],weight_decay=.01)
    hist=[]
    for ep in range(plan['epochs']['pretrain']):
        losses=[]
        for ix in torch.randperm(len(x)).split(512):
            corrupt=x[ix]*(torch.rand_like(x[ix])>=.15)
            out=net(corrupt)
            loss=F.mse_loss(head(out['tokens'].mean(1)),x[ix])+.5*F.cross_entropy(out['risk_logits'],j[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        hist.append(float(np.mean(losses)))
    return hist

def fit(job):
    tag,seed,data,run=job
    root=run/'neural'
    name=f'{tag}_{seed}'
    path=root/(name+'.pt')
    info=root/(name+'.json')
    if info.exists() and path.exists() and digest(path)==read(info)['sha256']:
        return name+' already complete'
    print('Training',name,flush=True)
    t0=time.perf_counter()
    cfg=read(root/'inputs.json')
    plan=read(run/'plan.json')
    x,o,j,y=tensors(frame(data,'train',cfg),cfg)
    vx,vo,_,vy=tensors(frame(data,'validation',cfg),cfg)
    idx=vy>=0
    vx,vo,vy=vx[idx],vo[idx],vy[idx].numpy()
    torch.manual_seed(seed)
    net=network(tag,cfg)
    ssl=tag in ('ssl','full')
    pll=tag in ('pll','full')
    hist=pretrain(net,x,j,plan) if ssl else []
    mode='shallow' if tag=='sg' else 'deep'
    epochs=plan['epochs'][mode]
    opt=torch.optim.AdamW(net.parameters(),lr=plan['lr'][mode],weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-4)
    weights=torch.tensor(cfg['train_counts'],dtype=torch.float32).rsqrt()
    risk_w=torch.ones(len(x))
    if pll:
        m=pll_mask(j,y)
        partial=m.any(1)
        q=m/m.sum(1,keepdim=True).clamp_min(1.)
    best=-1.
    history=[]
    for ep in range(epochs):
        net.train()
        losses=[]
        for ix in torch.randperm(len(x)).split(plan['batch_size'][mode]):
            out=net(x[ix],o[ix])
            loss=compute_sg_edl_total_loss(out,j[ix],risk_w[ix],y[ix],weights,ep,anneal_epochs=20 if tag=='sg' else 12,
                                          kl_max_fused=.15,kl_max_mfg=.35)['total']
            if pll and ep>=6:
                keep=partial[ix]
                if keep.any():
                    wq=q[ix[keep]]*weights
                    weak=-(wq*out['probs_fused'][keep].clamp_min(1e-12).log()).sum()/wq.sum().clamp_min(1e-8)
                    loss=loss+.3*min(1.,(ep-5)/8.)*weak
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        sched.step()
        net.eval()
        row={'epoch':ep+1,'loss':float(np.mean(losses))}
        with torch.no_grad():
            if pll and ep>=5:
                p=net(x[partial],o[partial])['probs_fused']*m[partial]
                q[partial]=.85*q[partial]+.15*p/p.sum(1,keepdim=True)
                check((q*(1-m)).sum()==0 and torch.allclose(q[partial].sum(1),torch.ones(int(partial.sum())),atol=1e-5),'weak update')
            if ep%2==1:
                pred=net(vx,vo)['probs_fused'].argmax(1).numpy()
                f1=f1_score(vy,pred,labels=np.arange(8),average='macro',zero_division=0)
                score=float(.5*((pred==vy).mean()+f1))
                row.update(val_score=score,val_hits=int((pred==vy).sum()),val_macro_f1=float(f1))
                if score>best:
                    best,chosen,state=score,ep+1,copy.deepcopy(net.state_dict())
        history.append(row)
    torch.save(state,path)
    save(info,dict(tag=tag,model=NAMES[tag],seed=seed,selected_epoch=chosen,score=best,
                   parameters=sum(p.numel() for p in net.parameters()),sha256=digest(path),
                   pretrain=hist,history=history,elapsed_s=time.perf_counter()-t0))
    return f'{name} epoch {chosen} validation score {best:.4f}, {time.perf_counter()-t0:.1f}s'

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=DATA)
    ap.add_argument('--run',type=Path,default=RUN)
    ap.add_argument('--workers',type=int,default=4)
    opt=ap.parse_args()
    check(not (opt.run/'neural/frozen.json').exists(),'frozen run, refusing retraining')
    cfg=prepare(opt.data,opt.run)
    print('Training single-cause counts:',cfg['train_counts'],'PLL:',cfg['partial_count'],flush=True)
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for output in pool.map(fit,[(tag,s,opt.data,opt.run) for tag in TAGS for s in SEEDS]):
            print(output,flush=True)
