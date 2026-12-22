"""Frozen replay for the display/communication separability repair.

The conditional heads are fitted on exact single-cause training rows only.  They
reallocate probability mass already assigned by the deep model to LCD_CONTACT /
LCD_DRIVER and RS485_JOINT / RS485_DEVICE.  No validation or test labels enter
the fit or model selection.
"""
from pathlib import Path
import sys, json, hashlib, copy
import numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'meter_generator_reflow_v73'))
import train_v7 as v
from baselines_v7 import metrics, calibrate, temperature

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'outputs'/'meter_display_model_repair_20261214'
DATA=HERE.parents[2]/'outputs'/'meter_samples_reflow_v73_20261214'
RUN=HERE.parents[2]/'outputs'/'meter_display_v73_20261214'
CFG=v.read(RUN/'neural'/'inputs.json')
SEEDS=(17,43,101)
TAGS=('ssl','full','debias')
CAUSES=v.CODES

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def model_for(tag, seed):
    # fit_repair's construction is repeated explicitly so this replay has no
    # dependency on a training process or mutable module state.
    import fit_repair as fr
    net=fr.net_for(tag)
    pt=OUT/'neural'/f'{tag}_{seed}.pt'
    info=load(pt.with_suffix('.json'))
    if digest(pt)!=info['sha256']: raise ValueError(f'weight hash mismatch {pt}')
    net.load_state_dict(torch.load(pt,weights_only=True,map_location='cpu'))
    net.eval()
    return net

def raw_features(d):
    """Causal LCD/RS485 features from the 48-column input whitelist."""
    # LCD mechanism features include continuous missing-segment behaviour and
    # incoming lot margin.  The topology terms are only engineering features
    # derived from the observed count, with 6x7 retained as a stated simulator
    # assumption rather than a hidden label.
    m=d['lcd_missing_segments'].to_numpy(float)
    comm=d['comm_failures'].to_numpy(float)
    def block(z, width):
        return np.c_[z, np.log1p(np.maximum(z,0)), np.maximum(z-width,0),
                     np.maximum(width-z,0), (z==width).astype(float),
                     (z==width+1).astype(float)]
    lcd=np.c_[block(m,6), d[['lcd_incoming_lot_margin_proxy','placement_offset_sim_mm',
                              'aoi_wetting_fraction_sim']].to_numpy(float)]
    rs=np.c_[block(comm,1), d[['rs485_incoming_lot_margin_proxy','solder_paste_lot_activity_proxy',
                               'placement_offset_sim_mm','aoi_wetting_fraction_sim']].to_numpy(float)]
    return lcd,rs

def fit_head(X,y):
    scaler=StandardScaler().fit(X)
    z=scaler.transform(X)
    clf=LogisticRegression(C=1.0,max_iter=2000,class_weight='balanced',solver='lbfgs',random_state=17)
    clf.fit(z,y)
    return scaler,clf

def head_json(s,c):
    return dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),coef=c.coef_.tolist(),intercept=c.intercept_.tolist(),classes=c.classes_.tolist())

def deep_probs(net,x,o):
    with torch.no_grad(): return net(x,o)['probs_fused'].numpy()

def predict_prob(models,x,o):
    return np.mean([deep_probs(m,x,o) for m in models],axis=0)

def apply_heads(p,d,heads,keys=('lcd','rs485')):
    out=p.copy()
    lcd,rs=raw_features(d)
    for cols,X,key in [([4,7],lcd,'lcd'),([3,6],rs,'rs485')]:
        if key not in keys: continue
        sc,cl=heads[key]
        q=cl.predict_proba(sc.transform(X))
        mass=out[:,cols].sum(1)
        out[:,cols]=mass[:,None]*q
    out/=out.sum(1,keepdims=True)
    return out

def eval_row(name,p,y):
    o,bc,rank,cm=metrics(p,y)
    row={'model':name,**o,'lcd_contact_hits':int(cm[4,4]),'lcd_driver_hits':int(cm[7,7]),
         'rs485_joint_hits':int(cm[3,3]),'rs485_device_hits':int(cm[6,6])}
    return row,bc,rank,cm

def main():
    train=v.frame(DATA,'train',CFG); val=v.frame(DATA,'validation',CFG); test=v.frame(DATA,'test',CFG)
    tx,to,tj,ty=v.tensors(train,CFG); vx,vo,vj,vy=v.tensors(val,CFG); xx,xo,xj,xy=v.tensors(test,CFG)
    keepv=(vy>=0).numpy(); keept=(xy>=0).numpy()
    # Validation model selection uses the predeclared average of three seeds.
    ensembles={}
    val_rows=[]
    for tag in TAGS:
        ms=[model_for(tag,s) for s in SEEDS]
        pv=predict_prob(ms,vx[keepv],vo[keepv]); y=vy[keepv].numpy()
        row,_,_,_=eval_row(tag,pv,y); val_rows.append(row); ensembles[tag]=ms
    val_df=pd.DataFrame(val_rows)
    # The strongest repair candidate is fixed before test replay.  Ties prefer
    # the simpler SSL model, then the debiased PLL model.
    order={'ssl':0,'debias':1,'full':2}
    chosen=sorted(TAGS,key=lambda t:(-float(val_df.loc[val_df.model==t,'score'].iloc[0]),order[t]))[0]
    models=ensembles[chosen]
    pvt=predict_prob(models,vx[keepv],vo[keepv]); pyt=predict_prob(models,xx[keept],xo[keept])
    # Calibration is fit on validation only and then frozen.
    temp=calibrate(pvt,vy[keepv].numpy()); pvt=temperature(pvt,temp); pyt=temperature(pyt,temp)
    # Conditional heads use exact training labels, and are evaluated/locked on
    # validation before the final test replay.
    exact=ty.numpy()>=0
    lcd,rs=raw_features(train)
    heads={'lcd':fit_head(lcd[exact & np.isin(ty.numpy(),[4,7])],ty.numpy()[exact & np.isin(ty.numpy(),[4,7])]==7),
           'rs485':fit_head(rs[exact & np.isin(ty.numpy(),[3,6])],ty.numpy()[exact & np.isin(ty.numpy(),[3,6])]==6)}
    # The four combinations are defined before looking at test labels.  The
    # validation composite score selects among no head, LCD head, RS485 head,
    # or both heads.
    combos=[(),('lcd',),('rs485',),('lcd','rs485')]
    combo_rows=[]
    for keys in combos:
        q=apply_heads(pvt,val.loc[keepv].reset_index(drop=True),heads,keys)
        row,_,_,_=eval_row('heads_'+('_'.join(keys) if keys else 'none'),q,vy[keepv].numpy())
        combo_rows.append(row)
    best_combo=max(combos,key=lambda keys: next(r['score'] for r in combo_rows if r['model']=='heads_'+('_'.join(keys) if keys else 'none')))
    # pyt was calibrated together with pvt above. Do not apply temperature twice.
    ptt=pyt
    pth=apply_heads(ptt,test.loc[keept].reset_index(drop=True),heads,best_combo)
    final=pth
    out=OUT/'replay'; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(val_rows).to_csv(out/'validation_ensemble_candidates.csv',index=False)
    pd.DataFrame(combo_rows).to_csv(out/'validation_head_selection.csv',index=False)
    rows=[]
    for name,p in [('deep_calibrated',ptt),('selected_repair',final)]:
        row,bc,rank,cm=eval_row(name,p,xy[keept].numpy()); rows.append(row)
        pd.DataFrame(bc).assign(model=name).to_csv(out/f'test_per_class_{name}.csv',index=False)
        np.savetxt(out/f'test_confusion_{name}.csv',cm,fmt='%d',delimiter=',')
    pd.DataFrame(rows).to_csv(out/'test_metrics.csv',index=False)
    pd.DataFrame({'sample_id':test.loc[keept,'sample_id'].to_numpy(),'true':xy[keept].numpy(),
                  'pred':final.argmax(1),'rank':(np.argsort(-final,axis=1)==xy[keept].numpy()[:,None]).argmax(1)+1,
                  **{f'p_{c}':final[:,i] for i,c in enumerate(CAUSES)}}).to_csv(out/'test_predictions.csv',index=False)
    save(out/'conditional_heads.json',{k:head_json(*v) for k,v in heads.items()})
    save(out/'frozen.json',dict(dataset_hash= digest(DATA/'production.csv'),chosen_tag=chosen,temperature=temp,
         selected_conditional_heads=list(best_combo),validation_candidates=val_rows,validation_head_selection=combo_rows,
         replay_scope='Historical frozen test split used for internal development replay. Test labels were not used for fitting or selection.',
         scripts={p.name:digest(p) for p in [HERE/'fit_repair.py',HERE/'replay_repair.py']}))
    print(json.dumps(dict(chosen=chosen,temp=temp,selected_conditional_heads=list(best_combo),validation=val_rows,head=combo_rows,test=rows),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
