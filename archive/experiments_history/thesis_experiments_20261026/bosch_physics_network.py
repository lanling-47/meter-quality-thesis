"""Mechanism-restricted multi-view quantile reconstruction on real Bosch MES.

This is retrospective test consistency review, NOT manufacturing-cause diagnosis.
The entire target station is removed, including its voltage and availability mask.
No serial, timestamp, test status, repair label or derived target value is an input.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '.codex_analysis/GBH2-24_20260930_105717/GBH2-24/MES 生产记录.xlsx'
OUT = ROOT / 'bosch_mechanism_network'
GROUPS = {
    'WP2': ['WP2RunInHalfVolt', 'WP2RunInFullVolt', 'WP2RunInHalfCurrent', 'WP2RunInFullCurrent'],
    'WP3': ['WP3RunInVolt', 'WP3RunInCurrent'],
    'WP6': ['WP6NoloadVolt', 'WP6NoloadCurrent'],
    'WP5': ['WP5ClutchTorq'],
    'WP7': ['WP7LeakageCurrent1', 'WP7LeakageCurrent2'],
}
FIELDS = sum(GROUPS.values(), [])
GROUP_INDEX = [[FIELDS.index(f) for f in fs] for fs in GROUPS.values()]
TARGETS = ['WP3RunInCurrent', 'WP6NoloadCurrent', 'WP5ClutchTorq',
           'WP7LeakageCurrent1', 'WP7LeakageCurrent2']
UNITS = ['A', 'A', 'Nm', 'mA', 'mA']
TARGET_INDEX = [FIELDS.index(f) for f in TARGETS]
TARGET_GROUP = [1, 2, 3, 4, 4]
SEEDS = [20261026, 20261027, 20261028]
MODES = ['residual_mlp', 'dense_attention', 'mechanism_attention', 'no_anchor', 'soft_prior_attention']
TAUS = (.1, .5, .9)
DEVICE = torch.device('cuda')


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adapter():
    spec = importlib.util.spec_from_file_location('bosch_data_reader', ROOT/'run_bosch_multimodal_gpu.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.load_adapter()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def valid_value(event, field):
    value = event['values'].get(field)
    if value is None or not math.isfinite(value) or event['counts'].get(field) != 1:
        return False
    # A zero with status 0 cannot distinguish unexecuted testing from a true zero.
    if value == 0 and event['states'].get(field) == '0':
        return False
    if field.startswith('WP7Leakage'):
        return value >= 0
    return value > 0


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time(); mes = adapter().load_mes(SOURCE)
    first = {}
    for e in mes['events'].values():
        if e['date'] is not None and e['serial']:
            if e['serial'] not in first or e['date'] < first[e['serial']]['date']:
                first[e['serial']] = e
    events = sorted(first.values(), key=lambda e: (e['date'], e['serial']))
    raw = np.array([[e['values'].get(f) if e['values'].get(f) is not None else np.nan
                     for f in FIELDS] for e in events], dtype=np.float32)
    valid = np.array([[valid_value(e, f) for f in FIELDS] for e in events], dtype=bool)
    dates = np.array([str(e['date'].date()) for e in events])
    serial = np.array([e['serial'] for e in events])
    types = np.array([e['type']+' | '+e['tool'] for e in events])
    days = sorted(set(dates)); n = len(days)
    if n < 10:
        raise ValueError('Need >=10 complete calendar dates for independent temporal partitions')
    # Preserve a final 20% by date; split the preceding dates into fit/tune/calibrate.
    cuts = [int(n*.6), int(n*.7), int(n*.8)]
    day_groups = np.split(np.array(days), cuts)
    split = np.empty(len(events), dtype='<U12')
    for name, ds in zip(['train','validation','calibration','test'], day_groups):
        split[np.isin(dates, ds)] = name
    assert all(np.any(split == s) for s in ['train','validation','calibration','test'])
    assert len(set(serial)) == len(serial)
    vocab = sorted(set(types[split == 'train']))
    cat = np.array([vocab.index(t) if t in vocab else len(vocab) for t in types], dtype=np.int64)
    center, scale = [], []
    for j in range(len(FIELDS)):
        x = raw[(split == 'train') & valid[:,j], j]
        if len(x) < 10:
            raise ValueError(f'Insufficient train observations: {FIELDS[j]}')
        c = float(np.median(x)); s = float(1.4826*np.median(abs(x-c)))
        if s < 1e-5:
            s = max(float(np.std(x)), .01)
        center.append(c); scale.append(s)
    center=np.array(center,np.float32); scale=np.array(scale,np.float32)
    z = np.where(valid, (raw-center)/scale, 0)
    z = np.clip(z, -15, 15).astype(np.float32)
    y = ((raw[:,TARGET_INDEX]-center[TARGET_INDEX])/scale[TARGET_INDEX]).astype(np.float32)
    ym = valid[:,TARGET_INDEX]
    y = np.where(ym, y, 0).astype(np.float32)
    state_audit = {f:dict(Counter(e['states'].get(f,'missing') for e in events)) for f in FIELDS}
    report = {'source_sha256':sha(SOURCE), 'rows':mes['rows'], 'events':len(mes['events']),
              'first_devices':len(events), 'fields':FIELDS, 'targets':TARGETS, 'units':UNITS,
              'center':center.tolist(),'scale':scale.tolist(),'vocab':vocab,
              'splits':{s:{'devices':int(sum(split==s)), 'days':sorted(set(dates[split==s])),
                   'valid_targets':{f:int(sum(ym[split==s,j])) for j,f in enumerate(TARGETS)}}
                   for s in ['train','validation','calibration','test']},
              'valid_fields':{f:int(sum(valid[:,j])) for j,f in enumerate(FIELDS)},
              'state_counts':state_audit,
              'zero_policy':'Exclude zero+state0 as unavailable; retain positive state2 and positive state0; no status values supplied to network.',
              'task':'Retrospective station reconstruction. WP3 may use WP6 and vice versa. Not an early forecast.',
              'excluded_fields':['WP4ImpactEnergy','WP1DummyCurrent10','WP7Volt','WP7Current','WP7Similarity'],
              'source_seconds':time.time()-start}
    np.savez_compressed(OUT/'data.npz',raw=raw,valid=valid,z=z,y=y,ym=ym,cat=cat,
                        split=split,dates=dates,serial=serial,types=types,center=center,scale=scale)
    dump(OUT/'data_audit.json',report)
    print(json.dumps(report['splits'],ensure_ascii=False),flush=True)


def load_data():
    data = dict(np.load(OUT/'data.npz', allow_pickle=False))
    meta = json.loads((OUT/'data_audit.json').read_text(encoding='utf-8'))
    assert meta['source_sha256'] == sha(SOURCE), 'Raw workbook changed; prepare again'
    return data, meta


def allowed_groups(target, dense=False):
    if dense:
        return [g for g in range(5) if g != TARGET_GROUP[target]]
    return [0,2] if target == 0 else ([0,1] if target == 1 else [])


def features(data, target, dense=False):
    cols = sum((GROUP_INDEX[g] for g in allowed_groups(target,dense)), [])
    ncat = int(data['ncat'])
    onehot = np.eye(ncat+1,dtype=np.float32)[data['cat']]
    return np.column_stack([data['z'][:,cols],data['valid'][:,cols].astype(np.float32),onehot])


def fit_anchors(data):
    """Train-only ridge mean and train conditional quantiles, alpha chosen on tuning dates."""
    anchors = np.zeros_like(data['y']); specs=[]
    for t in range(len(TARGETS)):
        x = np.column_stack([np.ones(len(data['y'])),features(data,t)]).astype(np.float64)
        tr=(data['split']=='train') & data['ym'][:,t]
        va=(data['split']=='validation') & data['ym'][:,t]
        results=[]
        for alpha in [.01,.1,1.,10.,100.]:
            penalty=np.eye(x.shape[1])*alpha;penalty[0,0]=0
            coef=np.linalg.solve(x[tr].T@x[tr]+penalty,x[tr].T@data['y'][tr,t])
            results.append((float(np.abs(x[va]@coef-data['y'][va,t]).mean()),alpha,coef))
        loss,alpha,coef=min(results,key=lambda r:r[0]); anchors[:,t]=x@coef
        specs.append({'target':TARGETS[t],'alpha':alpha,'coefficient':coef.tolist(),
                      'feature_fields':[FIELDS[j] for g in allowed_groups(t) for j in GROUP_INDEX[g]],
                      'validation_normalized_mae':loss})
    return anchors.astype(np.float32), specs


class ReviewNet(nn.Module):
    def __init__(self,ncat,mode='mechanism_attention',width=32,dropout=.1):
        super().__init__();self.mode=mode;self.width=width
        if mode == 'soft_prior_attention':
            # Weak statistical links can capture common unobserved manufacturing
            # variation, without interpreting them as physical causal edges.
            self.cross_view_logit=nn.Parameter(torch.full((5,),-2.0))
        self.context=nn.Embedding(ncat+1,width)
        if mode != 'residual_mlp':
            self.task=nn.Parameter(torch.randn(5,width)*.02)
            self.encoders=nn.ModuleList([nn.Sequential(nn.Linear(2*len(c),width),nn.GELU(),nn.Linear(width,width)) for c in GROUP_INDEX])
            self.attention=nn.MultiheadAttention(width,2,dropout=dropout,batch_first=True)
            self.norm=nn.LayerNorm(width)
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Dropout(dropout),nn.Linear(width,3)) for _ in TARGETS])
        if mode == 'residual_mlp':
            self.mlp=nn.ModuleList([nn.Sequential(nn.Linear(2*sum(len(GROUP_INDEX[g]) for g in allowed_groups(t))+width,width*2),
                   nn.GELU(),nn.Dropout(dropout),nn.Linear(width*2,width)) for t in range(5)])

    def forward(self,z,valid,cat,anchor):
        ctx=self.context(cat); outputs=[]
        # Target-specific query has no observed target value. Disallowed stations are
        # never encoded into this target's attention tokens or validity masks.
        for t in range(5):
            groups=allowed_groups(t,self.mode in ['dense_attention','soft_prior_attention'])
            if self.mode=='residual_mlp':
                cols=sum((GROUP_INDEX[g] for g in groups),[])
                hidden=self.mlp[t](torch.cat([z[:,cols],valid[:,cols],ctx],dim=-1))
            else:
                tokens=[ctx];padding=[torch.zeros(len(z),device=z.device,dtype=torch.bool)]
                for g in groups:
                    cols=GROUP_INDEX[g]
                    tokens.append(self.encoders[g](torch.cat([z[:,cols],valid[:,cols]],-1)))
                    padding.append(~valid[:,cols].bool().any(-1))
                query=(ctx+self.task[t]).unsqueeze(1)
                key=torch.stack(tokens,dim=1)
                if self.mode == 'soft_prior_attention':
                    strong=allowed_groups(t)
                    log_gate=F.logsigmoid(self.cross_view_logit[t])
                    biases=torch.stack([ctx.new_zeros(())]+[ctx.new_zeros(()) if g in strong else log_gate for g in groups])
                    attn_mask=biases[None,:].expand(len(z),-1).masked_fill(torch.stack(padding,dim=1),float('-inf'))
                    attn_mask=attn_mask[:,None,:].repeat_interleave(2,dim=0)
                    hidden,_=self.attention(query,key,key,attn_mask=attn_mask,need_weights=False)
                else:
                    hidden,_=self.attention(query,key,key,key_padding_mask=torch.stack(padding,dim=1),need_weights=False)
                hidden=self.norm(query[:,0]+hidden[:,0])
            raw=self.heads[t](torch.cat([hidden,ctx],-1))
            median=raw[:,0]+(0 if self.mode=='no_anchor' else anchor[:,t])
            outputs.append(torch.stack([median-F.softplus(raw[:,1]),median,median+F.softplus(raw[:,2])],-1))
        return torch.stack(outputs,dim=1)


def pinball(pred,y,mask):
    err=y[:,:,None]-pred
    tau=torch.tensor(TAUS,device=pred.device)
    losses=torch.maximum(tau*err,(tau-1)*err).mean(-1)
    per_target=(losses*mask).sum(0)/mask.sum(0).clamp_min(1)
    return per_target.mean()


def tensors(data,anchors):
    return {k:torch.as_tensor(data[k],device=DEVICE,dtype=torch.long if k=='cat' else torch.float32)
            for k in ['z','valid','cat','y','ym']} | {'anchor':torch.as_tensor(anchors,device=DEVICE)}


@torch.no_grad()
def infer(model,ts,idx=None):
    model.eval()
    if idx is None:idx=torch.arange(len(ts['z']),device=DEVICE)
    parts=[]
    for batch in idx.split(2048):
        parts.append(model(ts['z'][batch],ts['valid'][batch],ts['cat'][batch],ts['anchor'][batch]).cpu().numpy())
    return np.concatenate(parts)


def check_implementation(data,anchors,meta):
    seed_all(SEEDS[0]);model=ReviewNet(data['ncat']).to(DEVICE).eval()
    ts=tensors(data,anchors); ix=torch.arange(min(64,len(data['y'])),device=DEVICE)
    with torch.no_grad():
        ref=model(ts['z'][ix],ts['valid'][ix],ts['cat'][ix],ts['anchor'][ix])
        assert torch.all(ref[:,:,0]<=ref[:,:,1]) and torch.all(ref[:,:,1]<=ref[:,:,2])
        errors={}
        for t in range(5):
            z=ts['z'][ix].clone();v=ts['valid'][ix].clone()
            forbidden=[g for g in range(5) if g not in allowed_groups(t)]
            cols=sum((GROUP_INDEX[g] for g in forbidden),[])
            z[:,cols]=torch.randn_like(z[:,cols])*100;v[:,cols]=1-v[:,cols]
            new=model(z,v,ts['cat'][ix],ts['anchor'][ix])
            err=float((new[:,t]-ref[:,t]).abs().max());assert err==0,(t,err)
            errors[TARGETS[t]]=err
        assert torch.isfinite(pinball(ref,ts['y'][ix],ts['ym'][ix]))
    # Verify the train-only linear anchor is also independent of forbidden fields.
    anchor_errors={}
    for t,spec in enumerate(meta['anchor_specs']):
        alt={**data,'z':data['z'].copy(),'valid':data['valid'].copy()}
        cols=sum((GROUP_INDEX[g] for g in range(5) if g not in allowed_groups(t)),[])
        alt['z'][:,cols]=777;alt['valid'][:,cols]=~alt['valid'][:,cols]
        a=features(data,t);b=features(alt,t);assert np.array_equal(a,b)
        anchor_errors[TARGETS[t]]=0
    model.train();optim=torch.optim.AdamW(model.parameters(),lr=.003)
    initial=float(pinball(model(ts['z'][ix],ts['valid'][ix],ts['cat'][ix],ts['anchor'][ix]),ts['y'][ix],ts['ym'][ix]))
    for _ in range(60):
        optim.zero_grad(set_to_none=True)
        loss=pinball(model(ts['z'][ix],ts['valid'][ix],ts['cat'][ix],ts['anchor'][ix]),ts['y'][ix],ts['ym'][ix])
        loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optim.step()
    model.eval()
    final=float(pinball(model(ts['z'][ix],ts['valid'][ix],ts['cat'][ix],ts['anchor'][ix]),ts['y'][ix],ts['ym'][ix]))
    assert final < initial, (initial,final)
    # Check group target is invariant to its own station for dense and MLP variants too.
    for mode in ['dense_attention','residual_mlp','no_anchor','soft_prior_attention']:
        m=ReviewNet(data['ncat'],mode).to(DEVICE).eval()
        with torch.no_grad():
            pred=m(ts['z'][ix],ts['valid'][ix],ts['cat'][ix],ts['anchor'][ix])
            for t in range(5):
                z=ts['z'][ix].clone();v=ts['valid'][ix].clone();cols=GROUP_INDEX[TARGET_GROUP[t]]
                z[:,cols]=500;v[:,cols]=1-v[:,cols]
                changed=m(z,v,ts['cat'][ix],ts['anchor'][ix])
                assert torch.equal(pred[:,t],changed[:,t]),(mode,t)
    checks={'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
            'target_and_forbidden_station_prediction_max_change':errors,
            'anchor_forbidden_field_max_change':anchor_errors,
            'quantiles_ordered':True,'all_modes_target_station_invariant':True,
            'minibatch_initial_pinball':initial,'minibatch_final_pinball':final,
            'disjoint_serials':len(set(data['serial']))==len(data['serial']),
            'forward_manufacturing_branch':'disabled: no true process or original material inputs',
            'physical_residual_loss':'disabled: no identified dynamic parameters'}
    dump(OUT/'implementation_checks.json',checks);print(json.dumps(checks),flush=True)


def train(data,anchors,meta,mode,seed,epochs=160,patience=20):
    seed_all(seed);start=time.time();model=ReviewNet(data['ncat'],mode).to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    ts=tensors(data,anchors)
    tr=torch.as_tensor(np.flatnonzero(data['split']=='train'),device=DEVICE)
    va=torch.as_tensor(np.flatnonzero(data['split']=='validation'),device=DEVICE)
    best=math.inf;best_state=None;stale=0;history=[];best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();order=tr[torch.randperm(len(tr),device=DEVICE)];losses=[]
        for ix in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            pred=model(ts['z'][ix],ts['valid'][ix],ts['cat'][ix],ts['anchor'][ix])
            loss=pinball(pred,ts['y'][ix],ts['ym'][ix])
            if mode == 'soft_prior_attention':
                loss=loss+.002*torch.sigmoid(model.cross_view_logit).mean()
            if not torch.isfinite(loss):raise FloatingPointError((mode,seed,epoch))
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            pred=model(ts['z'][va],ts['valid'][va],ts['cat'][va],ts['anchor'][va])
            vl=float(pinball(pred,ts['y'][va],ts['ym'][va]))
        history.append({'epoch':epoch,'train_pinball':float(np.mean(losses)),'validation_pinball':vl})
        if vl < best-1e-5:
            best=vl;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if epoch==1 or epoch%20==0:
            print(f'{mode} seed={seed} epoch={epoch} train={np.mean(losses):.5f} val={vl:.5f} best={best:.5f}',flush=True)
        if stale>=patience:break
    model.load_state_dict(best_state)
    prediction=infer(model,ts)
    weights=OUT/f'{mode}_seed{seed}.pt'
    torch.save({'state_dict':best_state,'mode':mode,'seed':seed,'ncat':data['ncat'],'width':32,
                'best_epoch':best_epoch,'validation_pinball':best,'metadata':meta},weights)
    # Reload on CUDA: test deployment equivalence, not just serialization success.
    reloaded=ReviewNet(data['ncat'],mode).to(DEVICE)
    reloaded.load_state_dict(torch.load(weights,map_location=DEVICE)['state_dict'])
    check=infer(reloaded,ts);err=float(np.max(abs(prediction-check)));assert err<1e-6,err
    np.savez_compressed(OUT/f'{mode}_seed{seed}_pred.npz',pred=prediction)
    csv_write(OUT/f'{mode}_seed{seed}_history.csv',history)
    info={'method':mode,'seed':seed,'best_epoch':best_epoch,'epochs':epoch,'validation_pinball':best,
          'seconds':time.time()-start,'parameter_count':sum(p.numel() for p in model.parameters()),
          'checkpoint_sha256':sha(weights),'reload_max_difference':err}
    if mode == 'soft_prior_attention':
        info['learned_cross_view_prior_gate']=torch.sigmoid(model.cross_view_logit).detach().cpu().tolist()
    dump(OUT/f'{mode}_seed{seed}_training.json',info);print(json.dumps(info),flush=True)


def classical(data,anchors,dense=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    tr=data['split']=='train';va=data['split']=='validation'
    ridge=np.zeros((*data['y'].shape,3),np.float32);conditional=np.zeros_like(ridge)
    for t in range(5):
        m=tr & data['ym'][:,t]
        res=data['y'][m,t]-anchors[m,t]
        ridge[:,t]=anchors[:,t,None]+np.quantile(res,TAUS)[None,:]
        global_q=np.quantile(data['y'][m,t],TAUS)
        for cat in np.unique(data['cat']):
            cm=m & (data['cat']==cat)
            q=np.quantile(data['y'][cm,t],TAUS) if cm.sum()>=20 else global_q
            conditional[data['cat']==cat,t]=q
    if not dense:
        np.savez_compressed(OUT/'ridge_pred.npz',pred=ridge)
        np.savez_compressed(OUT/'conditional_pred.npz',pred=conditional)
    method='dense_gradient_boosting' if dense else 'hist_gradient_boosting'
    import joblib
    for seed in SEEDS:
        pred=np.zeros_like(ridge);specs=[];models={}
        with threadpool_limits(limits=4):
            for t in range(5):
                x=features(data,t,dense=dense);m=tr & data['ym'][:,t];v=va & data['ym'][:,t]
                for j,q in enumerate(TAUS):
                    choices=[]
                    for leaves in [7,15]:
                        model=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_leaf_nodes=leaves,
                              max_iter=150,learning_rate=.05,l2_regularization=1.,min_samples_leaf=30,
                              early_stopping=False,random_state=seed)
                        model.fit(x[m],data['y'][m,t]);p=model.predict(x[v]);err=data['y'][v,t]-p
                        loss=float(np.maximum(q*err,(q-1)*err).mean());choices.append((loss,leaves,model))
                    loss,leaves,model=min(choices,key=lambda c:c[0]);pred[:,t,j]=model.predict(x)
                    specs.append({'target':TARGETS[t],'quantile':q,'leaves':leaves,'validation_pinball':loss})
                    models[(t,j)]=model
        # Quantile rearrangement uses only predictions, never outcomes.
        pred=np.sort(pred,axis=-1)
        np.savez_compressed(OUT/f'{method}_seed{seed}_pred.npz',pred=pred)
        joblib.dump(models,OUT/f'{method}_seed{seed}.joblib')
        dump(OUT/f'{method}_seed{seed}_training.json',specs)
        print(f'{method} seed={seed} complete',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','check','train','classical','all'])
    ap.add_argument('--mode',choices=MODES);ap.add_argument('--seed',type=int)
    ap.add_argument('--epochs',type=int,default=160)
    ap.add_argument('--dense-baseline',action='store_true',help='Give HGB every non-target station for matched-information comparison')
    args=ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU training fallback disabled')
    if args.command in ['prepare','all']:prepare()
    if args.command=='prepare':return
    data,meta=load_data();data['ncat']=len(meta['vocab'])
    anchors,specs=fit_anchors(data);meta['anchor_specs']=specs
    dump(OUT/'model_metadata.json',meta);np.save(OUT/'anchors.npy',anchors)
    if args.command in ['check','all']:check_implementation(data,anchors,meta)
    if args.command in ['classical','all']:classical(data,anchors,dense=args.dense_baseline)
    if args.command in ['train','all']:
        for mode in ([args.mode] if args.mode else MODES):
            for seed in ([args.seed] if args.seed else SEEDS):
                train(data,anchors,meta,mode,seed,epochs=args.epochs)


if __name__=='__main__':main()
