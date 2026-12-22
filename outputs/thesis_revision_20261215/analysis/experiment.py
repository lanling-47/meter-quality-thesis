"""Frozen v7.3 supplemental design; work in outputs/thesis_revision_20261215/analysis."""
import sys,os,copy,time,json
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'meter-quality-system/experiments/meter_generator_reflow_v73'))
import train_v7 as v
import numpy as np,pandas as pd,torch
from torch import nn
from baselines_v7 import metrics,calibrate,temperature
from evidence_v7 import single_view_evidential_loss
torch.set_num_threads(1)
CFG=v.read(v.RUN/'neural/inputs.json')
PLAN=v.read(v.RUN/'plan.json')
WEIGHTS=HERE/'weights'
# First two validation dates: checkpoint selection; third: temperature; last two: threshold.
DATES=pd.read_csv(v.DATA/'source_mapping.csv',usecols=['sample_id','source_date']).set_index('sample_id',verify_integrity=True).source_date
TAGS=['fixed_avg','fixed_ds','sym_avg','sym_ds','direct','ssl','pll','exact']
def load(split,exact=False):
    d=v.frame(v.DATA,split,CFG)
    if exact:d=d[d.eligible_single_cause_label.eq(1)].copy()
    return d.reset_index(drop=True)
def data(exact):
    d=load('train',exact)
    cfg=copy.deepcopy(CFG)
    if exact:
        cfg['scalers']={'x':v.fit_scaler(v.manufacture(d,cfg)),'o':v.fit_scaler(d[cfg['obs']].to_numpy())}
    a=load('validation',True)
    a['day']=a.sample_id.map(DATES)
    days=sorted(a.day.unique())
    masks=[a.day.isin(t).to_numpy() for t in (days[:2],days[2:3],days[3:])]
    assert [int(k.sum()) for k in masks]==[100,60,37] and len(set(d.batch_id)&set(a.batch_id))==0
    return d,cfg,a,masks
def net_for(tag):
    net=v.network('base',CFG)
    for p in net.tokenizer.projectors:p.norm=nn.Identity()
    if tag.startswith('fixed'):
        # Input-independent trainable query; other weights receive identical initialization.
        net.global_query=nn.Parameter(net.pre_query.detach().clone())
        net.cross_attn.register_forward_pre_hook(lambda module,args:(net.global_query.expand(args[0].shape[0],-1,-1),args[1],args[2]))
    if tag.endswith('avg'):
        # Match total concentration; only the normalized class allocation is replaced.
        def hook(module,args,z):
            if 'alpha_fused' in z:
                z['probs_fused']=(z['probs_obs']+z['probs_mfg'])/2
                z['alpha_fused']=z['probs_fused']*z['alpha_fused'].sum(-1,keepdim=True)
            return z
        net.register_forward_hook(hook)
    return net
def train_one(tag,seed):
    pt=WEIGHTS/f'{tag}_{seed}.pt'; meta=pt.with_suffix('.json')
    if pt.exists() and meta.exists() and v.read(meta)['sha256']==v.digest(pt):return pt.stem+' saved'
    start=time.time()
    exact=tag=='exact'
    d,cfg,a,masks=data(exact)
    x,o,j,y=v.tensors(d,cfg)
    va=a[masks[0]]
    vx,vo,_,vy=v.tensors(va,cfg)
    torch.manual_seed(seed)
    net=net_for(tag)
    if tag not in ('exact','direct','pll'):v.pretrain(net,x,j,PLAN)
    pll=tag not in ('exact','direct','ssl')
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,36,eta_min=1e-4)
    count=torch.tensor(cfg['train_counts'],dtype=torch.float32)
    weights=count.rsqrt()
    adj=(count/count.sum()).pow(-.3)
    mask=v.pll_mask(j,y); partial=mask.any(1); q=mask/mask.sum(1,keepdim=True).clamp_min(1.)
    best=-1; history=[]
    for ep in range(36):
        net.train()
        for ix in torch.randperm(len(x)).split(64 if exact else 512):
            z=net(x[ix],o[ix])
            if exact:
                ann=min(1.,(ep+1)/12)
                loss=sum(coef*single_view_evidential_loss(z['alpha_'+side],y[ix],weights,kl*ann)
                         for side,coef,kl in [('fused',1.,.15),('obs',.5,.15),('mfg',.5,.35)])
            else:
                loss=v.compute_sg_edl_total_loss(z,j[ix],torch.ones(len(ix)),y[ix],weights,ep,anneal_epochs=12,kl_max_fused=.15,kl_max_mfg=.35)['total']
            if pll and ep>=6 and partial[ix].any():
                k=partial[ix]; wq=q[ix[k]]*weights
                loss=loss-.3*min(1.,(ep-5)/8)*(wq*z['probs_fused'][k].clamp_min(1e-12).log()).sum()/wq.sum().clamp_min(1e-8)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        sched.step();net.eval()
        with torch.no_grad():
            if pll and ep>=5:
                p=net(x[partial],o[partial])['probs_fused']*mask[partial]*adj
                q[partial]=.85*q[partial]+.15*p/p.sum(1,keepdim=True)
                assert torch.allclose(q[partial].sum(1),torch.ones(int(partial.sum())),atol=1e-5)
            if ep%2==1 and (not exact or ep==35):
                score=metrics(net(vx,vo)['probs_fused'].numpy(),vy.numpy())[0]['score']
                history.append([ep+1,score])
                if score>best:best,chosen,state=score,ep+1,copy.deepcopy(net.state_dict())
    torch.save(state,pt)
    v.save(meta,dict(tag=tag,seed=seed,epoch=chosen,score=best,history=history,sha256=v.digest(pt),seconds=time.time()-start))
    return f'{pt.stem} epoch {chosen} {time.time()-start:.1f}s'
if __name__=='__main__':
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    assert v.digest(v.DATA/'production.csv')==CFG['hashes']['production.csv']
    plan=dict(tags=TAGS,seeds=list(v.SEEDS),protocol='retrospective, train 10000 or 860 exact only, validation days 2 / 1 / 2 for choice / temperature / LAC, test once all fixed models; no model replacement. Exact-only: single configuration, 36 epochs, 64/case batch. All other neural cells 36 epochs 512, best checkpoint every two epochs. Mean uses unchanged total fusion concentration.',script=v.digest(Path(__file__)),dataset=CFG['hashes'])
    if (HERE/'plan.json').exists():assert v.read(HERE/'plan.json')==plan
    else:v.save(HERE/'plan.json',plan)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(train_one,t,s) for t in TAGS for s in v.SEEDS]
        for r in as_completed(jobs):print(r.result(),flush=True)
