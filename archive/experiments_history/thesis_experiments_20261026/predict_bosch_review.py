"""CUDA inference on new MES measurements using the trained three-seed ensemble.

Input JSON: product (exact code | model), measurements (original units),
availability (optional field->bool; explicitly mark unexecuted/invalid tests false).
No repair labels or process/root-cause claims are involved.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

import bosch_physics_network as net


def arrays(payload,meta):
    product=payload['product']
    if product not in meta['vocab']:
        return None
    raw=np.full((1,len(net.FIELDS)),np.nan,np.float32)
    valid=np.zeros_like(raw,dtype=bool)
    for j,field in enumerate(net.FIELDS):
        value=payload.get('measurements',{}).get(field)
        ok=payload.get('availability',{}).get(field,True)
        if value is None or not ok:continue
        value=float(value)
        if not math.isfinite(value):continue
        if (field.startswith('WP7Leakage') and value>=0) or value>0:
            raw[0,j]=value;valid[0,j]=True
    center=np.asarray(meta['center'],np.float32);scale=np.asarray(meta['scale'],np.float32)
    z=np.clip(np.where(valid,(raw-center)/scale,0),-15,15).astype(np.float32)
    data={'raw':raw,'valid':valid,'z':z,'cat':np.array([meta['vocab'].index(product)]),
          'ncat':len(meta['vocab'])}
    anchor=np.zeros((1,5),np.float32)
    for t,spec in enumerate(meta['anchor_specs']):
        feat=net.features(data,t)
        anchor[:,t]=np.column_stack([np.ones(1),feat])@np.asarray(spec['coefficient'])
    return data,anchor


class ReviewPredictor:
    def __init__(self,model_dir=net.OUT):
        self.path=Path(model_dir)
        if not torch.cuda.is_available():raise RuntimeError('CUDA required by this experiment')
        self.meta=json.loads((self.path/'model_metadata.json').read_text(encoding='utf-8'))
        self.results=json.loads((self.path/'experiment_results.json').read_text(encoding='utf-8'))
        self.mode=self.results['primary_method']
        self.models=[]
        for seed in net.SEEDS:
            ckpt=torch.load(self.path/f'{self.mode}_seed{seed}.pt',map_location='cuda')
            model=net.ReviewNet(len(self.meta['vocab']),self.mode).cuda().eval()
            model.load_state_dict(ckpt['state_dict']);self.models.append(model)

    @torch.no_grad()
    def predict(self,payload):
        built=arrays(payload,self.meta)
        if built is None:
            return {'status':'reject_unseen_product','product':payload['product'],
                    'reason':'产品码与型号组合不在训练支持范围；需要补充该产品数据后验证。'}
        data,anchor=built
        z=torch.as_tensor(data['z'],device='cuda');v=torch.as_tensor(data['valid'],device='cuda',dtype=torch.float32)
        c=torch.as_tensor(data['cat'],device='cuda');a=torch.as_tensor(anchor,device='cuda')
        pred=np.mean([m(z,v,c,a).cpu().numpy() for m in self.models],axis=0)[0]
        valid=data['valid'][0,net.TARGET_INDEX];q=float(self.results['threshold']);outputs=[];scores=[]
        for t,field in enumerate(net.TARGETS):
            j=net.TARGET_INDEX[t];scale=self.meta['scale'][j];center=self.meta['center'][j]
            p=pred[t]*scale+center;observed=float(data['raw'][0,j]) if valid[t] else None
            if valid[t]:
                y=(observed-center)/scale;scores.append(max(float(pred[t,0]-y),float(y-pred[t,2]),0.))
            outputs.append({'target':field,'unit':net.UNITS[t],'observed':observed,
                'q10':float(p[0]),'q50':float(p[1]),'q90':float(p[2]),
                'joint_calibrated_lower':float(p[0]-q*scale),'joint_calibrated_upper':float(p[2]+q*scale),
                'conditioning_stations':[list(net.GROUPS)[g] for g in net.allowed_groups(t,self.mode in ['soft_prior_attention','dense_attention'])],
                'strong_prior_stations':[list(net.GROUPS)[g] for g in net.allowed_groups(t)],
                'conditioning_policy':'full target station excluded; product condition always available'})
        score=max(scores) if scores else None
        return {'status':'scored' if scores else 'reject_no_observed_targets','product':payload['product'],
                'model':self.mode,
                'task':'retrospective test consistency review','score':score,'threshold':q,
                'candidate':bool(score>q) if scores else None,'observed_targets':int(valid.sum()),
                'outputs':outputs,'root_cause':'not available: no process/original material evidence',
                'probability_claim':'empirical calibration on known products only; not a fault probability or FPR guarantee'}


def self_check(predictor):
    data,meta=net.load_data();ix=int(np.flatnonzero((data['split']=='test')&data['ym'].any(-1))[0])
    payload={'product':str(data['types'][ix]),
        'measurements':{f:float(data['raw'][ix,j]) for j,f in enumerate(net.FIELDS) if data['valid'][ix,j]},
        'availability':{f:bool(data['valid'][ix,j]) for j,f in enumerate(net.FIELDS)}}
    result=predictor.predict(payload)
    reference=np.mean([np.load(predictor.path/f'{predictor.mode}_seed{s}_pred.npz')['pred'][ix] for s in net.SEEDS],axis=0)
    centers=data['center'][net.TARGET_INDEX];scales=data['scale'][net.TARGET_INDEX]
    actual=np.array([[r['q10'],r['q50'],r['q90']] for r in result['outputs']])
    err=float(np.max(abs(actual-(reference*scales[:,None]+centers[:,None]))))
    assert err<2e-5,err
    assert predictor.predict({'product':'not-in-training','measurements':{}})['status']=='reject_unseen_product'
    assert predictor.predict({'product':payload['product'],'measurements':{}})['status']=='reject_no_observed_targets'
    station_errors={}
    for t,field in enumerate(net.TARGETS):
        alt=copy.deepcopy(payload)
        for station_field in list(net.GROUPS.values())[net.TARGET_GROUP[t]]:
            alt['measurements'][station_field]=777.0
            alt['availability'][station_field]=not payload['availability'][station_field]
        altered=predictor.predict(alt)
        station_errors[field]=max(abs(altered['outputs'][t][q]-result['outputs'][t][q]) for q in ['q10','q50','q90'])
        assert station_errors[field]==0,(field,station_errors[field])
    net.dump(net.OUT/'example_real_test_input_anonymous.json',payload)
    net.dump(net.OUT/'example_real_test_review.json',result)
    report={'standalone_vs_batch_max_difference_original_units':err,
            'trained_ensemble_target_station_perturbation_max_change':station_errors,
            'unseen_product_rejected':True,'all_missing_target_rejected':True,
            'example_source':'one actual held-out test device; ID omitted'}
    net.dump(net.OUT/'inference_checks.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--output',type=Path)
    ap.add_argument('--self-check',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4);predictor=ReviewPredictor()
    if args.self_check:self_check(predictor)
    else:
        if args.input is None:ap.error('--input required unless --self-check')
        payload=json.loads(args.input.read_text(encoding='utf-8-sig'));result=predictor.predict(payload)
        if args.output:net.dump(args.output,result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
