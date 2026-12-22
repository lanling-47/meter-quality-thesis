"""Train amplitude-preserving v7.3 diagnostic models. No test samples in fitting."""
import sys, os, time, copy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
SRC=HERE.with_name('meter_generator_reflow_v73')
sys.path.insert(0,str(SRC))
import train_v7 as v
import numpy as np
import torch
from torch import nn
from baselines_v7 import metrics
from train_v7 import read, save, digest, check, DATA, RUN, SEEDS, CODES
import sklearn
OUT=RUN.with_name('meter_display_model_repair_20261214')
WEIGHTS=OUT/'neural'
ABL=OUT/'normalization_ablation'
CTRL=OUT/'control'/'neural'
CFG=read(RUN/'neural/inputs.json')
TAGS=('ssl','full','debias')
PLAN=read(RUN/'plan.json')
torch.set_num_threads(2)

def manifest():
    check(v.inputs_hash(DATA,RUN)==CFG['hashes'],'old input hash mismatch')
    check(v.layout(read(DATA/'model_contract.json'))['groups']==CFG['groups'],'group mismatch')
    return dict(source=CFG['hashes'],scalers=digest(RUN/'neural/inputs.json'),script=digest(Path(__file__)),
        metrics=digest(SRC/'baselines_v7.py'),runtime=dict(torch=str(torch.__version__),numpy=np.__version__,
        sklearn=sklearn.__version__,pandas=v.pd.__version__),original_runtime=CFG['versions'],
        training=PLAN,actual_variants=list(TAGS),pretraining='All three use original masked pretraining',
        normalization='Column scaling on train, no LayerNorm before GLU, retain output LayerNorm',
        pll=dict(ssl='none',full='original',debias='original with masked posterior / train prior^0.3 on update'),
        selection='Per seed every 2 epochs by validation 0.5*(accuracy+macro F1). No test in fitting.',
        downstream='Train-only conditional logistic heads for display and communication. Compare on validation and lock before replay.',
        scope='Internal development with known historical test results. No changes to generated units or labels.')

def net_for(tag):
    model=v.network('base', CFG)
    if tag not in ('ctrl_base','ctrl_full'):
        for layer in model.tokenizer.projectors:
            layer.norm=nn.Identity()
            if tag=='no_input_or_output_norm':
                layer.out_norm=nn.Identity()
    return model

def train_one(job):
    tag,seed=job
    stem=WEIGHTS/f'{tag}_{seed}'
    meta,pt=stem.with_suffix('.json'),stem.with_suffix('.pt')
    if meta.exists() and pt.exists() and digest(pt)==read(meta)['sha256']:
        return str(stem)+' complete'
    t0=time.perf_counter()
    x,o,j,y=v.tensors(v.frame(DATA,'train',CFG),CFG)
    vx,vo,_,vy=v.tensors(v.frame(DATA,'validation',CFG),CFG)
    keep=vy>=0
    vx,vo,vy=vx[keep],vo[keep],vy[keep].numpy()
    torch.manual_seed(seed)
    net=net_for(tag)
    pre=v.pretrain(net,x,j,PLAN)
    epochs=PLAN['epochs']['deep']
    opt=torch.optim.AdamW(net.parameters(),lr=PLAN['lr']['deep'],weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-4)
    counts=torch.tensor(CFG['train_counts'],dtype=torch.float32)
    weights=counts.rsqrt()
    adj=(counts/counts.sum()).pow(-.3) if tag=='debias' else torch.ones_like(counts)
    risk_weight=torch.ones(len(x))
    pll=tag!='ssl'
    mask=v.pll_mask(j,y)
    partial=mask.any(1)
    q=mask/mask.sum(1,keepdim=True).clamp_min(1.)
    history=[]
    best=-1
    for ep in range(epochs):
        net.train()
        losses=[]
        for ix in torch.randperm(len(x)).split(PLAN['batch_size']['deep']):
            out=net(x[ix],o[ix])
            loss=v.compute_sg_edl_total_loss(out,j[ix],risk_weight[ix],y[ix],weights,ep,
                      anneal_epochs=12,kl_max_fused=.15,kl_max_mfg=.35)['total']
            if pll and ep>=6:
                k=partial[ix]
                if k.any():
                    wq=q[ix[k]]*weights
                    weak=-(wq*out['probs_fused'][k].clamp_min(1e-12).log()).sum()/wq.sum().clamp_min(1e-8)
                    loss=loss+.3*min(1.,(ep-5)/8.)*weak
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        sched.step()
        net.eval()
        row=dict(epoch=ep+1,loss=float(np.mean(losses)))
        with torch.no_grad():
            if pll and ep>=5:
                p=net(x[partial],o[partial])['probs_fused']*mask[partial]*adj
                q[partial]=.85*q[partial]+.15*p/p.sum(1,keepdim=True)
                check((q*(1-mask)).sum()==0 and torch.allclose(q[partial].sum(1),
                    torch.ones(int(partial.sum())),atol=1e-5),'PLL outside mask')
                row['mean_soft_target']=q[partial].mean(0).tolist()
            if ep%2==1:
                results=metrics(net(vx,vo)['probs_fused'].numpy(),vy)[0]
                score=results['score']
                row.update(val_score=score,val_hits=results['hits'],val_macro_f1=results['macro_f1'])
                if score>best:
                    best,chosen,state=score,ep+1,copy.deepcopy(net.state_dict())
        history.append(row)
    torch.save(state,pt)
    save(meta,dict(tag=tag,seed=seed,selected_epoch=chosen,score=best,parameters=sum(p.numel() for p in net.parameters()),
                   sha256=digest(pt),pretrain=pre,history=history,elapsed_s=time.perf_counter()-t0))
    return f'{stem.name} epoch {chosen} val score {best:.4f} time {time.perf_counter()-t0:.1f}s'

if __name__=='__main__':
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    check(not (OUT/'frozen.json').exists(),'frozen')
    plan=OUT/'train_protocol.json'
    if not plan.exists():
        save(plan,manifest())
    check(read(plan)==manifest(),'training plan changed')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for msg in pool.map(train_one,[(tag,s) for tag in TAGS for s in SEEDS]):
            print(msg,flush=True)
