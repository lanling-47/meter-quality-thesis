"""Align the frozen repair replay with the archived public baselines."""
from pathlib import Path
import sys, numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'meter_generator_reflow_v73'))
from baselines_v7 import metrics
import train_v7 as v
import replay_repair as rr

OUT=rr.OUT/'replay'
pred=pd.read_csv(OUT/'test_predictions.csv')
public=pd.read_csv(rr.RUN/'public'/'test_predictions.csv')
public=public[public.inputs.eq('fused') & public.algorithm.isin(['RandomForest','LightGBM'])].copy()
rows=[]
for name,p in [('selected_repair',pred),('RandomForest',public[public.algorithm.eq('RandomForest')]),('LightGBM',public[public.algorithm.eq('LightGBM')])]:
    q=p.sort_values('sample_id')
    if name=='selected_repair':
        y=q.true.to_numpy()
    else:
        y=q.confirmed_cause_code.map(v.CODES.index).to_numpy()
    probs=q[[f'p_{c}' for c in v.CODES]].to_numpy()
    o,bc,rank,cm=metrics(probs,y)
    row={'model':name,**o,'lcd_contact_hits':int(cm[4,4]),'lcd_contact_n':int((y==4).sum()),
         'lcd_driver_hits':int(cm[7,7]),'lcd_driver_n':int((y==7).sum()),
         'display_balanced_recall':float(.5*(cm[4,4]/max(1,(y==4).sum())+cm[7,7]/max(1,(y==7).sum()))),
         'rs485_joint_hits':int(cm[3,3]),'rs485_joint_n':int((y==3).sum()),
         'rs485_device_hits':int(cm[6,6]),'rs485_device_n':int((y==6).sum())}
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT/'baseline_comparison.csv',index=False)
base=public[public.algorithm.eq('RandomForest')][['sample_id','confirmed_cause_code','prediction']].rename(columns={'prediction':'rf_pred'})
deep=pred[['sample_id','true','pred']].rename(columns={'true':'true_idx','pred':'deep_pred'})
deep['confirmed_cause_code']=deep.true_idx.map(lambda i:v.CODES[int(i)])
m=base.merge(deep,on=['sample_id','confirmed_cause_code'],validate='one_to_one')
pair=pd.DataFrame({'rf_correct':m.rf_pred.to_numpy()==m.confirmed_cause_code.to_numpy(),'deep_correct':m.deep_pred.to_numpy()==m.true_idx.to_numpy()})
pair.to_csv(OUT/'paired_top1.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
print('paired',pair.value_counts().to_dict())
