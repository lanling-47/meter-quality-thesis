"""Independent retrospective Bosch analysis. No source or frozen model is modified."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wasserstein_distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = ROOT/'archive/experiments_history/thesis_experiments_20261026/bosch_mechanism_network'
FIG = OUT/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
    'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'savefig.dpi':220,'pdf.fonttype':42})
NAMES = {'conditional':'型号条件分位数','ridge':'岭回归',
    'hist_gradient_boosting':'工位硬限制梯度提升树','dense_gradient_boosting':'全工位梯度提升树',
    'residual_mlp':'残差多层感知机','dense_attention':'全连接注意力网络',
    'mechanism_attention':'机理硬限制注意力网络','no_anchor':'无锚点硬限制注意力网络',
    'soft_prior_attention':'机理软先验注意力网络'}
TARGET_LABELS=['运行电流','空载电流','离合器限矩','漏电通道1','漏电通道2']
PRIMARY='soft_prior_attention'
SEEDS=[20261026,20261027,20261028]
SPLITS=['train','validation','calibration','test']
SPLIT_LABELS={'train':'训练','validation':'验证','calibration':'校准','test':'测试'}


def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def save_csv(name,rows):
    if rows:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(rows[0])); w.writeheader(); w.writerows(rows)


def save_fig(fig,name):
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',pad_inches=.15)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def threshold(scores,alpha=.05):
    x=np.sort(scores)
    k=math.ceil((len(x)+1)*(1-alpha))
    return float(x[k-1]) if k<=len(x) else math.inf


def main():
    protocol={'date':'2026-12-15','design':'retrospective exploratory analysis of previously examined temporal test data',
        'source_and_frozen_models_unchanged':True,'new_training':False,
        'primary':'existing validation-selected soft_prior_attention retained',
        'comparators':list(NAMES),'alpha':.05,
        'exploratory_calibration_rules':['frozen_global','validation_residual_scaled','product_conditional','product_conditional_residual_scaled','per_target_bonferroni'],
        'residual_scale':'validation per-target median absolute error, numerical floor 1e-3 training-normalized units',
        'product_calibration_min_n':100,'fallback':'original global cutoff for products with fewer than 100 active calibration devices',
        'new_primary_or_operating_rule_selected_on_test':False,
        'limitation':'Time drift and only 3 test dates prevent an unconditional coverage or causality claim.'}
    protocol_path=OUT/'retrospective_protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding='utf-8'))==protocol
    else:
        dump('retrospective_protocol.json',protocol)
    d=dict(np.load(OLD/'data.npz',allow_pickle=False))
    meta=json.loads((OLD/'model_metadata.json').read_text(encoding='utf-8'))
    fields=meta['fields']; targets=meta['targets']; tidx=[fields.index(t) for t in targets]
    support=d['cat']<len(meta['vocab']); active=d['ym'].any(-1)&support
    test=(d['split']=='test')&active; cal=(d['split']=='calibration')&active
    masks=d['ym']; y=d['y']; scales=d['scale'][tidx]; centers=d['center'][tidx]
    native=dict(np.load(OUT/'source_ranges_anonymous.npz',allow_pickle=False))
    hashes=native['device_id']; assert len(set(hashes))==len(hashes)
    source_lower=native['lower'][:,tidx]; source_upper=native['upper'][:,tidx]
    source_below=masks&(d['raw'][:,tidx]<source_lower)
    source_above=masks&(d['raw'][:,tidx]>source_upper)
    preds={}; details=[]; summaries=[]; extras={}; stratified=[]
    with (OLD/'metrics_summary.csv').open(encoding='utf-8-sig',newline='') as f:
        historical={row['method']:row for row in csv.DictReader(f)}
    for method in NAMES:
        paths=[OLD/f'{method}_pred.npz'] if method in ['conditional','ridge'] else [OLD/f'{method}_seed{s}_pred.npz' for s in SEEDS]
        pp=[np.load(p,allow_pickle=False)['pred'] for p in paths]
        p=pp[0] if len(pp)==1 else np.mean(pp,axis=0)
        assert p.shape==(len(y),5,3) and np.isfinite(p).all()
        assert np.all(np.diff(p,axis=-1)>=-1e-6)
        preds[method]=p
        excess=np.maximum(np.maximum(p[:,:,0]-y,y-p[:,:,2]),0)
        score=np.where(masks,excess,-np.inf).max(-1)
        q=threshold(score[cal]); candidate=test&(score>q)
        extras[method]={'excess':excess,'score':score,'q':q,'candidate':candidate}
        for split in SPLITS:
            sm=(d['split']==split)&support
            for t,target in enumerate(targets):
                m=sm&masks[:,t]; e=y[m,t]-p[m,t,1]; qerr=y[m,t,None]-p[m,t,:]
                details.append({'method':method,'method_name':NAMES[method],'split':split,'target':target,
                    'target_name':TARGET_LABELS[t],'unit':meta['units'][t],'n':int(m.sum()),
                    'mae':float(abs(e).mean()*scales[t]),'rmse':float(np.sqrt(np.mean(e**2))*scales[t]),
                    'bias_prediction_minus_observed':float(-e.mean()*scales[t]),
                    'normalized_mae':float(abs(e).mean()),
                    'normalized_pinball':float(np.maximum(np.array([.1,.5,.9])*qerr,(np.array([.1,.5,.9])-1)*qerr).mean()),
                    'raw_80pct_interval_coverage':float(np.mean((y[m,t]>=p[m,t,0])&(y[m,t]<=p[m,t,2]))),
                    'raw_interval_width':float(np.mean(p[m,t,2]-p[m,t,0])*scales[t]),
                    'calibrated_95pct_marginal_coverage':float(np.mean(excess[m,t]<=q)),
                    'calibrated_interval_width':float(np.mean(p[m,t,2]-p[m,t,0]+2*q)*scales[t])})
        rows=[r for r in details if r['method']==method and r['split']=='test']
        val=[r for r in details if r['method']==method and r['split']=='validation']
        row={'method':method,'method_name':NAMES[method],
            'validation_macro_pinball':float(np.mean([r['normalized_pinball'] for r in val])),
            'test_macro_normalized_mae':float(np.mean([r['normalized_mae'] for r in rows])),
            'test_macro_pinball':float(np.mean([r['normalized_pinball'] for r in rows])),
            'calibration_devices':int(cal.sum()),'joint_threshold':q,
            'test_scored_devices':int(test.sum()),'test_candidates':int(candidate.sum()),
            'test_empirical_joint_coverage':float(np.mean(score[test]<=q))}
        old=historical[method]
        for key in ['test_macro_normalized_mae','test_macro_pinball','joint_threshold','test_empirical_joint_coverage']:
            assert np.isclose(row[key],float(old[key]),atol=5e-6), (method,key,row[key],old[key])
        assert int(old['test_candidates'])==row['test_candidates']
        summaries.append(row)
        for group_key in ['dates','types']:
            for group in sorted(set(d[group_key][test])):
                sm=test&(d[group_key]==group)
                stratified.append({'method':method,'stratum':group_key,'group':str(group),
                    'n_scored':int(sm.sum()),'candidates':int((sm&candidate).sum()),
                    'joint_coverage':float(np.mean(score[sm]<=q)),
                    'device_mean_normalized_mae':float(np.mean(np.where(masks,abs(y-p[:,:,1]),0)[sm].sum(-1)/masks[sm].sum(-1)))})
    save_csv('model_comparison_recomputed.csv',summaries)
    save_csv('endpoint_metrics_recomputed.csv',details)
    save_csv('temporal_and_product_performance.csv',stratified)
    p=preds[PRIMARY]; info=extras[PRIMARY]; cand=info['candidate']; q=info['q']
    dominant=np.where(masks,info['excess'],-np.inf).argmax(-1)
    direction=np.where(y<p[:,:,0],'below',np.where(y>p[:,:,2],'above','inside'))
    diagnostics={'frozen_metrics_reconciled':True,'primary_name':NAMES[PRIMARY],
        'support_rejected_by_split':{s:int(((d['split']==s)&~support).sum()) for s in SPLITS},
        'no_targets_by_split':{s:int(((d['split']==s)&~masks.any(-1)).sum()) for s in SPLITS},
        'primary_candidates':int(cand.sum()),'candidate_main_targets':dict(Counter(targets[t] for t in dominant[cand])),
        'candidate_main_directions':dict(Counter(direction[i,dominant[i]] for i in np.flatnonzero(cand))),
        'candidate_all_leakage_values_inside_source_range':bool(np.all(~(source_below|source_above)[cand,3:])),
        'candidate_source_range_outside_any_of_five_targets':int((cand&(source_below|source_above).any(-1)).sum()),
        'candidate_product_counts':dict(Counter(d['types'][cand])),
        'leakage_fraction_of_macro_normalized_error_sum':float(sum(r['normalized_mae'] for r in details if r['method']==PRIMARY and r['split']=='test' and r['target'] in targets[3:])/sum(r['normalized_mae'] for r in details if r['method']==PRIMARY and r['split']=='test')),
        'candidate_set_jaccard':{m:float((cand&e['candidate']).sum()/(cand|e['candidate']).sum()) for m,e in extras.items()},
        'calibration_product_counts':dict(Counter(d['types'][cal])),
        'test_product_counts':dict(Counter(d['types'][test]))}
    range_rows=[]
    for t,target in enumerate(targets):
        m=test&masks[:,t]
        c=info['excess'][:,t]>q
        range_rows.append({'target':target,'target_name':TARGET_LABELS[t],'n':int(m.sum()),
            'source_lower_min':float(np.nanmin(source_lower[m,t])),
            'source_upper_max':float(np.nanmax(source_upper[m,t])),
            'source_below':int((m&source_below[:,t]).sum()),'source_above':int((m&source_above[:,t]).sum()),
            'statistical_marginal_outliers':int((m&c).sum()),
            'source_outside_and_joint_flag':int((m&(source_below[:,t]|source_above[:,t])&cand).sum()),
            'source_outside_without_joint_flag':int((m&(source_below[:,t]|source_above[:,t])&~cand).sum())})
    save_csv('source_ranges_vs_statistical_flags.csv',range_rows)
    candidate_rows=[]
    for i in np.flatnonzero(cand):
        t=dominant[i]; j=tidx[t]
        candidate_rows.append({'device_id':hashes[i],'date':str(d['dates'][i]),'product':str(d['types'][i]),
            'dominant_target':targets[t],'direction':direction[i,t],'observed':float(d['raw'][i,j]),
            'unit':meta['units'][t],'source_lower':float(native['lower'][i,j]),'source_upper':float(native['upper'][i,j]),
            'reference_lower':float((p[i,t,0]-q)*scales[t]+centers[t]),
            'reference_upper':float((p[i,t,2]+q)*scales[t]+centers[t]),
            'joint_score':float(info['score'][i]),'joint_threshold':q,
            'source_state':str(native['states'][i,j]),'identity_or_fault_confirmed':False})
    save_csv('statistical_candidates_anonymous.csv',candidate_rows)
    # Source states are not labels. Re-filtering here is sensitivity analysis without refitting.
    sensitivity=[]
    for rule,allowed in [('historical_positive_value_policy',None),('state_1_targets_only','1')]:
        mm=masks.copy()
        if allowed:
            mm &= native['states'][:,tidx]==allowed
        for method in ['hist_gradient_boosting',PRIMARY]:
            for t,target in enumerate(targets):
                m=test&mm[:,t]
                sensitivity.append({'rule':rule,'method':method,'target':target,'n':int(m.sum()),
                    'mae':float(np.mean(abs(y[m,t]-preds[method][m,t,1]))*scales[t])})
    save_csv('state_policy_sensitivity_no_refit.csv',sensitivity)
    # Audit product mix and drift separately within products, avoiding pooled confounding.
    product_rows=[]
    for product in sorted(set(d['types'])):
        for split in SPLITS:
            sel=(d['types']==product)&(d['split']==split)
            if not sel.any():
                continue
            row={'product':str(product),'split':split,'n_devices':int(sel.sum()),'supported':bool(support[sel][0]),
                'full_voltage_mode':float(Counter(d['raw'][sel&d['valid'][:,1],1]).most_common(1)[0][0])}
            product_rows.append(row)
    save_csv('product_and_voltage_mix.csv',product_rows)
    drift=[]
    for t,target in enumerate(targets):
        for product in ['ALL']+sorted(set(d['types'][test])):
            sm=np.ones(len(y),bool) if product=='ALL' else d['types']==product
            a=(d['split']=='train')&sm&masks[:,t]
            for split in ['validation','calibration','test']:
                b=(d['split']==split)&sm&masks[:,t]&support
                if a.sum()<10 or b.sum()<10:
                    continue
                xa=d['raw'][a,tidx[t]]; xb=d['raw'][b,tidx[t]]
                drift.append({'product':str(product),'target':target,'target_name':TARGET_LABELS[t],
                    'comparison':'train_to_'+split,'n_train':int(a.sum()),'n_later':int(b.sum()),
                    'train_median':float(np.median(xa)),'later_median':float(np.median(xb)),
                    'median_shift':float(np.median(xb)-np.median(xa)),
                    'wasserstein_raw_unit':float(wasserstein_distance(xa,xb)),
                    'train_scale':float(scales[t]),
                    'wasserstein_in_train_scale':float(wasserstein_distance(xa,xb)/scales[t])})
    save_csv('within_product_drift.csv',drift)
    # Conditioning on type removes some pooling effects, not unobserved confounding.
    corr_rows=[]; corr=np.full((11,11),np.nan)
    stations=['WP2']*4+['WP3']*2+['WP6']*2+['WP5']+['WP7']*2
    for j in range(11):
        for k in range(j+1,11):
            m=(d['split']=='train')&d['valid'][:,j]&d['valid'][:,k]
            a=d['raw'][m,j]; b=d['raw'][m,k]
            if np.ptp(a)==0 or np.ptp(b)==0:
                continue
            r=float(spearmanr(a,b).statistic); within=[]
            for product in sorted(set(d['types'][m])):
                u=d['types'][m]==product
                if u.sum()>=30 and np.ptp(a[u])>0 and np.ptp(b[u])>0:
                    within.append((u.sum(),float(spearmanr(a[u],b[u]).statistic)))
            if stations[j]!=stations[k]:
                corr[j,k]=corr[k,j]=r
            corr_rows.append({'field_a':fields[j],'field_b':fields[k],'n':int(m.sum()),'pooled_spearman':r,
                'median_within_product_spearman':float(np.median([x[1] for x in within])) if within else '',
                'within_product_groups':len(within),'same_station':stations[j]==stations[k]})
    save_csv('train_channel_correlations.csv',corr_rows)
    # Repeat evidence references the first-event interval without treating it as a new diagnosis.
    with (OUT/'repeat_event_values_anonymous.csv').open(encoding='utf-8-sig',newline='') as f:
        repeats=list(csv.DictReader(f))
    repeat_summary=[]
    for row in candidate_rows:
        rr=[r for r in repeats if r['device_id']==row['device_id'] and r['parameter']==row['dominant_target'] and int(r['event_rank'])>0 and r['usable']=='True']
        if not rr:
            continue
        last=max(rr,key=lambda r:int(r['event_rank']))
        repeat_summary.append({**row,'repeat_usable_events':len(rr),'last_time':last['event_time'],
            'last_observed':float(last['value']),'last_source_state':last['state'],
            'last_inside_first_event_interval':bool(row['reference_lower']<=float(last['value'])<=row['reference_upper']),
            'change_last_minus_first':float(last['value'])-row['observed']})
    save_csv('candidate_repeat_followup_anonymous.csv',repeat_summary)
    diagnostics['candidate_repeat_followup']={'with_later_usable_dominant_channel':len(repeat_summary),
        'later_inside_first_fixed_interval':sum(r['last_inside_first_event_interval'] for r in repeat_summary),
        'note':'Repeated measurements are observational, with no verified intervention and no refit or rescoring.'}
    # Post-hoc alternatives use validation/calibration only for their scale and cutoffs.
    calib_rows=[]; calib_target=[]; calibrated_predictions={}
    for method in ['hist_gradient_boosting',PRIMARY]:
        pp=preds[method]; raw_excess=extras[method]['excess']
        vscale=np.array([max(float(np.median(abs(y[(d['split']=='validation')&support&masks[:,t],t]-pp[(d['split']=='validation')&support&masks[:,t],t,1]))),1e-3) for t in range(5)])
        for mode in protocol['exploratory_calibration_rules']:
            weight=vscale if 'residual_scaled' in mode else np.ones(5)
            score=np.where(masks,raw_excess/weight,-np.inf).max(-1)
            global_q=threshold(score[cal]); cut=np.full(len(y),global_q)
            groups=[]
            if mode.startswith('product_conditional'):
                for product in sorted(set(d['types'][cal])):
                    cm=cal&(d['types']==product)
                    if cm.sum()>=protocol['product_calibration_min_n']:
                        gq=threshold(score[cm]); cut[d['types']==product]=gq
                        groups.append({'product':str(product),'n':int(cm.sum()),'threshold':gq})
            expansion=cut[:,None]*weight[None,:]
            if mode=='per_target_bonferroni':
                endpoint_q=np.array([threshold(raw_excess[cal&masks[:,t],t],.05/5) for t in range(5)])
                expansion=np.broadcast_to(endpoint_q,(len(y),5)).copy()
            outside=(raw_excess>expansion)&masks
            joint=~outside[test].any(-1); new_cand=test&outside.any(-1)
            compare=extras[method]['candidate']
            calib_rows.append({'method':method,'mode':mode,'n_scored':int(test.sum()),
                'test_candidates':int(new_cand.sum()),'test_joint_coverage':float(joint.mean()),
                'global_threshold':global_q if mode!='per_target_bonferroni' else '',
                'validation_residual_scales':json.dumps(weight.tolist()),
                'product_groups':json.dumps(groups,ensure_ascii=False),
                'candidate_jaccard_with_original':float((new_cand&compare).sum()/(new_cand|compare).sum())})
            calibrated_predictions[(method,mode)]=expansion
            for t,target in enumerate(targets):
                m=test&masks[:,t]
                calib_target.append({'method':method,'mode':mode,'target':target,'target_name':TARGET_LABELS[t],
                    'n':int(m.sum()),'coverage':float(np.mean(raw_excess[m,t]<=expansion[m,t])),
                    'average_width_raw_unit':float(np.mean(pp[m,t,2]-pp[m,t,0]+2*expansion[m,t])*scales[t])})
    save_csv('exploratory_calibration_summary.csv',calib_rows)
    save_csv('exploratory_calibration_by_target.csv',calib_target)
    dump('research_findings.json',diagnostics)
    # Figure 1 combines product mix with chronological, device-disjoint partitions.
    fig,axes=plt.subplots(2,1,figsize=(12,7.4),gridspec_kw={'height_ratios':[1,1.3]})
    days=sorted(set(d['dates'])); products=sorted(set(d['types'])); mix=np.array([[(d['dates']==day).sum() for day in days]])
    colors={'train':'#668fa3','validation':'#e0b568','calibration':'#83ab8c','test':'#a26769'}
    axes[0].bar(range(len(days)),[(d['dates']==day).sum() for day in days],color=[colors[str(d['split'][np.flatnonzero(d['dates']==day)[0]])] for day in days])
    axes[0].set(xticks=range(len(days)),xticklabels=[x[5:] for x in days],ylabel='首检设备数',title='首检设备的时间划分与产品组成')
    for split in SPLITS:
        axes[0].plot([],[],color=colors[split],lw=6,label=SPLIT_LABELS[split])
    axes[0].legend(ncol=4,frameon=False)
    heat=np.array([[np.sum((d['dates']==day)&(d['types']==prod)) for day in days] for prod in products])
    im=axes[1].imshow(heat,aspect='auto',cmap='Blues')
    axes[1].set(xticks=range(len(days)),xticklabels=[x[5:] for x in days],yticks=range(len(products)),yticklabels=[x.split(' | ')[0] for x in products],xlabel='2025 年 8 月检测日期',ylabel='产品码')
    fig.colorbar(im,ax=axes[1],label='设备数',shrink=.85)
    fig.tight_layout();save_fig(fig,'01_temporal_product_structure')
    # Figure 2 shows all outcomes, without implying that chosen neural model is best.
    fig,axes=plt.subplots(1,2,figsize=(12,5.6),gridspec_kw={'width_ratios':[1.25,1]})
    vals=[r['test_macro_normalized_mae'] for r in summaries]
    axes[0].barh([NAMES[r['method']] for r in summaries],vals,color=['#2b7387' if r['method']==PRIMARY else '#b7c8cc' for r in summaries])
    axes[0].invert_yaxis();axes[0].set(xlabel='测试宏平均标准化 MAE',title='全部冻结模型的独立复算')
    for i,value in enumerate(vals):
        axes[0].text(value+.008,i,f'{value:.3f}',va='center',fontsize=8)
    axes[0].set_xlim(0,1.65)
    selected=[r for r in details if r['method']==PRIMARY and r['split']=='test']
    shares=np.array([r['normalized_mae'] for r in selected]);axes[1].bar(TARGET_LABELS,shares,color=['#7c9cac']*3+['#b6796e']*2)
    axes[1].set(ylabel='通道标准化 MAE',title='漏电两通道占误差总和的 74.45%')
    axes[1].tick_params(axis='x',rotation=25);fig.tight_layout();save_fig(fig,'02_frozen_model_comparison')
    # Figure 3 emphasizes within-product drift; all data shown remain original.
    fig,axes=plt.subplots(1,3,figsize=(12,4.1))
    prod='3611B72100 | Rotary Hammer GBH 240'
    for ax,t in zip(axes,[2,3,4]):
        groups=[d['raw'][(d['split']==s)&(d['types']==prod)&masks[:,t],tidx[t]] for s in SPLITS]
        ax.boxplot(groups,labels=[SPLIT_LABELS[s] for s in SPLITS],showfliers=False,widths=.55,
            medianprops={'color':'#a44544'},boxprops={'color':'#46768a'})
        ax.set(title=TARGET_LABELS[t],ylabel=meta['units'][t]);ax.grid(axis='y',alpha=.2)
    fig.suptitle('同一产品码 3611B72100 的跨时段变化\n箱线图隐藏离群点符号，未删除任何观测',fontsize=11)
    fig.tight_layout();save_fig(fig,'03_within_product_drift')
    # Figure 4 separates statistical review from recorded program bounds.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,t in zip(axes,[3,4]):
        m=test&masks[:,t];a=d['raw'][m,tidx[t]]
        ax.hist(a,bins=np.linspace(0,2,81),color='#b6c8ce',label='全部有效测试读数')
        ax.hist(d['raw'][cand&masks[:,t],tidx[t]],bins=np.linspace(0,2,81),color='#b86f63',alpha=.9,label='联合统计复核候选中的读数')
        ax.axvline(0,color='#5b6473',ls='--');ax.axvline(2,color='#5b6473',ls='--',label='源表记录范围 0–2 mA')
        ax.set(xlabel='原始实测漏电流 / mA',ylabel='设备数（对数）',title=TARGET_LABELS[t],yscale='log',xlim=(-.03,2.06))
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('统计低读数偏离与工程越限分开解释',fontsize=12);fig.tight_layout();save_fig(fig,'04_leakage_statistical_vs_source_range')
    # Figure 5 exposes joint-calibration broadening in each native unit.
    fig,axes=plt.subplots(1,5,figsize=(15,4.2))
    modes=protocol['exploratory_calibration_rules']; short=['原全局','残差尺度','分型号','分型号+尺度','分通道校准']
    for t,ax in enumerate(axes):
        rr=[next(r for r in calib_target if r['method']==PRIMARY and r['mode']==mode and r['target']==targets[t]) for mode in modes]
        ax.bar(range(len(modes)),[r['average_width_raw_unit'] for r in rr],color=['#a8bec8','#5e8c9f','#bba58b','#83a28e','#c49a86'])
        ax.set(xticks=range(len(modes)),xticklabels=short,title=TARGET_LABELS[t],ylabel='平均区间宽度 / '+meta['units'][t]);ax.tick_params(axis='x',rotation=55)
    fig.suptitle('校准方式的回顾性敏感性分析\n各方案经验覆盖率不同，区间变短本身不构成性能提升',fontsize=11)
    fig.tight_layout();save_fig(fig,'05_calibration_width_sensitivity')
    print(json.dumps({'diagnostics':diagnostics,'calibration_exploration':calib_rows,'source_ranges':range_rows},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    main()
