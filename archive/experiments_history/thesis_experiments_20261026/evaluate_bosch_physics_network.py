"""Frozen-protocol evaluation, anomaly evidence and reproducible research report."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import bosch_physics_network as net

OUT=net.OUT
DELIVER=net.ROOT.parent/'outputs/bosch_mechanism_experiment_20261026'
ALPHA=.05


def freeze_protocol():
    obj={'alpha':ALPHA,'seeds':net.SEEDS,'neural_modes':net.MODES,
         'primary_selection':'validation macro normalized pinball, not repair overlap or test performance',
         'primary_model':'Choose mechanism_attention or soft_prior_attention by validation ensemble macro pinball, before reading test metrics; retain both.',
         'baselines':['conditional','ridge','hist_gradient_boosting','dense_gradient_boosting','residual_mlp','dense_attention','no_anchor'],
         'test_role':'single final temporal evaluation; no tuning of weights or candidate thresholds on repair hits',
         'calibration':'separate dates; max nonconformity over observed targets; ceil((n+1)*(1-alpha)); strict >',
         'ensemble':'average corresponding quantiles across all three fixed seeds; same 3 seeds for all stochastic methods',
         'interval_rule':'joint expansion in training robust output scale; empirical future-date coverage only',
         'reference_intervals':'conditional train empirical quantiles, ridge+train residual quantiles',
         'normalization':'training median and MAD only; fallback std for degenerate MAD; no target clipping',
         'repair_role':'posthoc exact string retrieval only; no verified healthy negatives or root causes',
         'uncertainty':'paired calendar-day cluster bootstrap descriptive only; test has only three dates',
         'mechanism_scope':'information routing and full-station masks; no calibrated physics residual, no causal identification'}
    obj['support_rule']='Reject unseen product-code/model combinations; exclude them from calibration and reported prediction metrics. Rule added after train-vocabulary audit, before test metrics.'
    path=OUT/'experiment_protocol.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8'))==obj,'Protocol already frozen with different settings'
    else:net.dump(path,obj)
    print('Evaluation protocol frozen',flush=True)


def select_on_validation():
    assert not (OUT/'experiment_results.json').exists(),'Primary selection must precede test evaluation'
    data,_=net.load_data();rows=[]
    for method in ['mechanism_attention','soft_prior_attention']:
        pred=np.mean([np.load(OUT/f'{method}_seed{s}_pred.npz')['pred'] for s in net.SEEDS],axis=0)
        r=metrics(pred,data,'validation',method)
        rows.append({'method':method,'validation_macro_pinball':float(np.mean([x['normalized_pinball'] for x in r]))})
    chosen=min(rows,key=lambda r:r['validation_macro_pinball'])['method']
    net.dump(OUT/'primary_selection_validation_only.json',{'selected':chosen,'candidate_validation_results':rows,
        'reason_for_extra_variant':'Hard mechanism isolation lost validation pinball to dense attention. Added weak learnable statistical links before test evaluation.',
        'test_metrics_used':False,'repair_records_used':False})
    print(json.dumps({'selected':chosen,'validation':rows}),flush=True)


def metrics(pred,data,split,method,seed='ensemble'):
    rows=[];ss=(data['split']==split)&supported(data)
    for t,name in enumerate(net.TARGETS):
        m=ss & data['ym'][:,t]
        y=data['y'][m,t];p=pred[m,t];err=y-p[:,1]
        scales=data['scale'][net.TARGET_INDEX[t]]
        qerr=y[:,None]-p
        pb=np.maximum(np.array(net.TAUS)*qerr,(np.array(net.TAUS)-1)*qerr).mean()
        rows.append({'method':method,'seed':seed,'split':split,'target':name,'n':int(m.sum()),
             'unit':net.UNITS[t],'mae':float(abs(err).mean()*scales),
             'rmse':float(np.sqrt(np.mean(err**2))*scales),'bias_prediction_minus_observed':float(-err.mean()*scales),
             'normalized_mae':float(abs(err).mean()),'normalized_pinball':float(pb),
             'raw_interval_coverage':float(np.mean((y>=p[:,0])&(y<=p[:,2]))),
             'raw_interval_width':float(np.mean(p[:,2]-p[:,0])*scales)})
    return rows


def supported(data):
    ncat=len(set(data['cat'][data['split']=='train']))
    return data['cat']<ncat


def repair_matches(data):
    """Retrieve original repair rows directly; no dependency on an old model's results."""
    from openpyxl import load_workbook
    source=net.SOURCE.parent/'GBH2-24 2026.08 维修记录.xlsx'
    book=load_workbook(source,read_only=True,data_only=True)
    sheet=book['所有生产日期'];records=defaultdict(list)
    for row_no,row in enumerate(sheet.iter_rows(min_row=2,max_col=13,values_only=True),2):
        if row[0]=='Overall Result' or row[4] in (None,''):continue
        records[str(row[4]).strip()].append({'row':row_no,'part':str(row[6] or ''),
            'model':str(row[1] or ''),'month':str(row[8] or '')})
    book.close();matched={}
    for ix,serial in enumerate(data['serial']):
        rows=records.get(str(serial))
        if not rows:continue
        date=str(data['dates'][ix]);month=date[5:7]+'.'+date[:4]
        matched[str(serial)]={'制造月份核对':'表面一致' if all(r['month']==month for r in rows) else '冲突待核',
            '维修部件':'；'.join(sorted({r['part'] for r in rows})),
            '维修型号原文':'；'.join(sorted({r['model'] for r in rows})),
            '维修原表行号':','.join(str(r['row']) for r in rows)}
    net.dump(OUT/'repair_source_audit.json',{'source_sha256':net.sha(source),'sheet':'所有生产日期',
        'repair_rows':sum(map(len,records.values())),'repair_unique_serial_strings':len(records),
        'first_mes_serial_string_overlap':len(matched),
        'month_coherent_overlap':sum(r['制造月份核对']=='表面一致' for r in matched.values()),
        'identity_confirmed':False})
    return matched


def calibrate(pred,data):
    noncon=np.maximum(np.maximum(pred[:,:,0]-data['y'],data['y']-pred[:,:,2]),0)
    noncon=np.where(data['ym'],noncon,-np.inf)
    score=noncon.max(-1)
    cal=(data['split']=='calibration') & data['ym'].any(-1) & supported(data)
    values=np.sort(score[cal]);k=math.ceil((len(values)+1)*(1-ALPHA))
    threshold=float(values[k-1]) if k<=len(values) else math.inf
    candidate=(score>threshold)&data['ym'].any(-1)&supported(data)
    return threshold,score,candidate


def bootstrap_comparison(data,pred,base):
    test=data['split']=='test';days=np.unique(data['dates'][test]);rng=np.random.default_rng(20261026)
    m=data['ym'][test];target=data['y'][test]
    # Each device contributes the mean normalized error of its available targets.
    e1=np.where(m,abs(target-pred[test,:,1]),0).sum(-1)/m.sum(-1).clip(1)
    e0=np.where(m,abs(target-base[test,:,1]),0).sum(-1)/m.sum(-1).clip(1)
    active=m.any(-1);ds=data['dates'][test];stats=[]
    for _ in range(2000):
        sampled=rng.choice(days,size=len(days),replace=True)
        ix=np.concatenate([np.flatnonzero((ds==d)&active) for d in sampled])
        stats.append(float((e1[ix]-e0[ix]).mean()))
    return {'mean_difference_device_macro_normalized_mae':float((e1[active]-e0[active]).mean()),
            'day_cluster_bootstrap_95pct':np.quantile(stats,[.025,.975]).tolist(),
            'test_dates':len(days),'limitation':'Only three calendar-day clusters; not strong significance evidence.'}


def build_outputs():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    DELIVER.mkdir(parents=True,exist_ok=True)
    data,meta=net.load_data()
    all_preds={};detail=[];traininfo=[]
    for method in ['conditional','ridge','hist_gradient_boosting','dense_gradient_boosting']+net.MODES:
        if method in ['conditional','ridge']:
            pred=np.load(OUT/f'{method}_pred.npz')['pred']
        else:
            seeds=[]
            for seed in net.SEEDS:
                p=np.load(OUT/f'{method}_seed{seed}_pred.npz')['pred'];seeds.append(p)
                detail+=metrics(p,data,'test',method,seed)
                if method in net.MODES:
                    traininfo.append(json.loads((OUT/f'{method}_seed{seed}_training.json').read_text(encoding='utf-8')))
            pred=np.mean(seeds,axis=0)
        assert np.isfinite(pred).all() and np.all(np.diff(pred,axis=-1)>=-1e-6)
        all_preds[method]=pred
        for split in ['validation','calibration','test']:
            detail+=metrics(pred,data,split,method)
    net.csv_write(OUT/'metrics_by_target_and_seed.csv',detail)
    summary=[];calibrations={}
    for method,pred in all_preds.items():
        val=[r for r in detail if r['method']==method and r['split']=='validation' and r['seed']=='ensemble']
        test=[r for r in detail if r['method']==method and r['split']=='test' and r['seed']=='ensemble']
        q,score,candidate=calibrate(pred,data)
        calibrations[method]={'threshold':q,'score':score,'candidate':candidate}
        tm=(data['split']=='test')&data['ym'].any(-1)&supported(data)
        cm=(data['split']=='calibration')&data['ym'].any(-1)&supported(data)
        full=(data['split']=='test')&data['ym'].all(-1)&supported(data)
        summary.append({'method':method,'validation_macro_pinball':float(np.mean([r['normalized_pinball'] for r in val])),
              'test_macro_normalized_mae':float(np.mean([r['normalized_mae'] for r in test])),
              'test_macro_pinball':float(np.mean([r['normalized_pinball'] for r in test])),
              'calibration_devices':int(cm.sum()),'joint_threshold':q,
              'test_scored_devices':int(tm.sum()),'test_candidates':int((candidate&tm).sum()),
              'test_empirical_joint_coverage':float(np.mean(score[tm]<=q)),
              'test_fully_observed_devices':int(full.sum()),
              'test_fully_observed_joint_coverage':float(np.mean(score[full]<=q))})
    net.csv_write(OUT/'metrics_summary.csv',summary)
    primary_name=json.loads((OUT/'primary_selection_validation_only.json').read_text(encoding='utf-8'))['selected']
    primary=all_preds[primary_name];cal=calibrations[primary_name]
    test_idx=np.flatnonzero((data['split']=='test')&data['ym'].any(-1)&supported(data))
    ranks=np.zeros(len(data['y']),dtype=int)
    order=test_idx[np.argsort(-cal['score'][test_idx],kind='stable')];ranks[order]=np.arange(1,len(order)+1)
    repairs=repair_matches(data)
    pred_rows=[];repair_rows=[];candidate_rows=[];endpoints=[]
    def device_hash(s):return hashlib.sha256(('bosch-device-v1:'+s).encode()).hexdigest()[:24]
    for ix in order:
        s=str(data['serial'][ix]);rr=repairs.get(s);m=data['ym'][ix]
        excess=np.maximum(np.maximum(primary[ix,:,0]-data['y'][ix],data['y'][ix]-primary[ix,:,2]),0)
        excess=np.where(m,excess,-np.inf);t=int(excess.argmax())
        target_scale=float(data['scale'][net.TARGET_INDEX[t]])
        target_center=float(data['center'][net.TARGET_INDEX[t]])
        direction='below' if data['y'][ix,t]<primary[ix,t,0] else ('above' if data['y'][ix,t]>primary[ix,t,2] else 'inside')
        r={'device_id':device_hash(s),'date':str(data['dates'][ix]),'product':str(data['types'][ix]),
           'rank':int(ranks[ix]),'score':float(cal['score'][ix]),'threshold':cal['threshold'],
           'candidate':bool(cal['candidate'][ix]),'most_deviant_target':net.TARGETS[t],
           'deviation_direction':direction,'observed_value':float(data['raw'][ix,net.TARGET_INDEX[t]]),
           'target_unit':net.UNITS[t],
           'target_calibrated_lower':float((primary[ix,t,0]-cal['threshold'])*target_scale+target_center),
           'target_calibrated_upper':float((primary[ix,t,2]+cal['threshold'])*target_scale+target_center),
           'engineering_disposition':'统计偏离待复核；尚无企业限值/测试模式，不能判为故障',
           'observed_targets':int(m.sum()),'repair_string_overlap':rr is not None,
           'manufacture_month_check':rr['制造月份核对'] if rr else '无维修交集；不等于健康',
           'repair_part_record':rr['维修部件'] if rr else '',
           'identity_status':'尚无企业正式型号与身份确证'}
        pred_rows.append(r)
        if r['candidate']:candidate_rows.append(r)
        if rr:
            repair_rows.append({**r,'repair_source_rows':rr['维修原表行号'],
                                'repair_model_raw':rr['维修型号原文']})
        for t,field in enumerate(net.TARGETS):
            if not m[t]:continue
            scale=float(data['scale'][net.TARGET_INDEX[t]]);center=float(data['center'][net.TARGET_INDEX[t]])
            p=primary[ix,t]*scale+center;y=float(data['raw'][ix,net.TARGET_INDEX[t]])
            endpoints.append({'device_id':r['device_id'],'date':r['date'],'target':field,'unit':net.UNITS[t],
                  'observed':y,'q10':float(p[0]),'q50':float(p[1]),'q90':float(p[2]),
                  'calibrated_lower':float(p[0]-cal['threshold']*scale),
                  'calibrated_upper':float(p[2]+cal['threshold']*scale),
                  'signed_residual':float(y-p[1])})
    net.csv_write(OUT/'test_device_predictions.csv',pred_rows)
    net.csv_write(OUT/'test_endpoint_predictions.csv',endpoints)
    net.csv_write(DELIVER/'新模型异常候选.csv',candidate_rows)
    net.csv_write(DELIVER/'新模型维修逐台对应.csv',repair_rows)
    net.csv_write(DELIVER/'模型比较_各目标与随机种子.csv',detail)
    net.csv_write(DELIVER/'模型比较_汇总.csv',summary)
    comparisons={m:bootstrap_comparison(data,primary,p) for m,p in all_preds.items() if m!=primary_name}
    # Future-date and product strata expose shortcuts/drift; no source date is a feature.
    strata=[]
    for kind in ['dates','types']:
        for group in np.unique(data[kind][test_idx]):
            ss=(data['split']=='test')&(data[kind]==group);active=ss&data['ym'].any(-1)
            for method,p in all_preds.items():
                for t in range(5):
                    m=ss&data['ym'][:,t]
                    if not m.any():continue
                    strata.append({'kind':kind,'group':str(group),'method':method,'target':net.TARGETS[t],
                         'n':int(m.sum()),'mae':float(np.mean(abs(data['y'][m,t]-p[m,t,1]))*data['scale'][net.TARGET_INDEX[t]])})
    net.csv_write(OUT/'date_and_product_strata.csv',strata)
    net.dump(OUT/'bootstrap_comparisons.json',comparisons)
    result={'primary_method':primary_name,'gpu': 'NVIDIA GeForce RTX 4060',
       'alpha':ALPHA,'threshold':cal['threshold'],'test_scored_devices':len(test_idx),
       'unsupported_by_split':{s:int(sum((data['split']==s)&~supported(data))) for s in ['train','validation','calibration','test']},
       'test_candidates':len(candidate_rows),'test_repair_string_overlap':len(repair_rows),
       'test_month_coherent_repair_overlap':sum(r['manufacture_month_check']=='表面一致' for r in repair_rows),
       'candidate_repair_string_overlap':sum(r['candidate'] for r in repair_rows),
       'candidate_month_coherent_repair_overlap':sum(r['candidate'] and r['manufacture_month_check']=='表面一致' for r in repair_rows),
       'all_identities_confirmed':False,'manufacturing_root_cause_validated':False,
       'metrics':summary,'training_runs':traininfo,'comparisons':comparisons,
       'new_protocol_vs_previous':'All first devices retained with missing-value masks; independent validation/calibration. Not directly comparable with old single-target 2187-device scores.'}
    net.dump(OUT/'experiment_results.json',result)
    # Figures use actual metrics, never illustrative/synthetic performance.
    methods=list(all_preds)
    fig,axes=plt.subplots(1,2,figsize=(12,5.2))
    labels={'conditional':'条件参考','ridge':'岭回归','hist_gradient_boosting':'梯度提升树',
            'residual_mlp':'残差MLP','dense_attention':'全连接注意力','mechanism_attention':'机理硬限制注意力',
            'no_anchor':'硬限制去除线性锚点','soft_prior_attention':'机理软先验注意力',
            'dense_gradient_boosting':'全工位梯度提升树'}
    for ax,key,title in zip(axes,['test_macro_normalized_mae','test_macro_pinball'],['测试集宏平均标准化MAE','测试集宏平均Pinball损失']):
        values=[next(r[key] for r in summary if r['method']==m) for m in methods]
        ax.barh([labels[m] for m in methods],values,color=['#2D748F' if m==primary_name else '#B6C7CE' for m in methods])
        ax.set_title(title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(DELIVER/'真实模型比较.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for seed in net.SEEDS:
        import csv
        h=list(csv.DictReader((OUT/f'{primary_name}_seed{seed}_history.csv').open(encoding='utf-8-sig')))
        axes[0].plot([int(r['epoch']) for r in h],[float(r['validation_pinball']) for r in h],label=str(seed))
    axes[0].set(xlabel='训练轮次',ylabel='验证Pinball',title=labels[primary_name]+'：真实训练记录');axes[0].legend(fontsize=8)
    score=cal['score'][test_idx];axes[1].hist(score,bins=50,color='#2D748F')
    axes[1].axvline(cal['threshold'],color='#AA493F',label='独立校准阈值')
    axes[1].set(xlabel='联合非一致分数',ylabel='设备数',title='测试设备异常分数分布');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(DELIVER/'训练与异常校准.png',dpi=180);plt.close(fig)
    write_report(data,meta,result,detail,repair_rows,labels,candidate_rows)
    print(json.dumps({k:v for k,v in result.items() if k not in ['metrics','training_runs','comparisons']},ensure_ascii=False,indent=2),flush=True)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def write_report(data,meta,result,detail,repair_rows,labels,candidate_rows):
    primary=next(r for r in result['metrics'] if r['method']==result['primary_method'])
    ridge=next(r for r in result['metrics'] if r['method']=='ridge')
    best=min(result['metrics'],key=lambda r:r['test_macro_normalized_mae'])
    outcome=(f"本轮完成9种方案比较。验证选定主模型为{labels[result['primary_method']]}，测试宏平均标准化MAE为{primary['test_macro_normalized_mae']:.5f}；"
             f"相对岭回归改善{100*(1-primary['test_macro_normalized_mae']/ridge['test_macro_normalized_mae']):.2f}%，"
             f"相对测试MAE最低的{labels[best['method']]}改善{100*(1-primary['test_macro_normalized_mae']/best['test_macro_normalized_mae']):.2f}%（负值表示更差）。"
             '主模型测试误差也高于全连接注意力；当前没有证据证明机理先验带来稳定性能优势。误差来源与工程解释见同目录的专项诊断报告。')
    lines=['# 博世电锤机理限制多视图网络：实现、调试与真实实验',
           '', '本次实现的是制造研究路线中的检测响应预测与异常复核子任务。尚无真实工艺参数和原装材料谱系，不能把结果写成制造根因诊断。',
           '', outcome,
           '', '## 1 实际实现',
           '', '网络以产品码与型号为条件，将WP2、WP3、WP6、WP5、WP7分别编码。硬约束版本中，WP3重建只使用WP2、WP6和产品条件；WP6重建只使用WP2、WP3和产品条件；限矩与绝缘使用条件参考。WP7两路共同遮蔽，避免两路互相抄答案。',
           '', '验证阶段发现硬隔离损失高于全连接注意力，因此在查看测试性能前加入软先验版本：上述机理相关连接保留较强先验，其余可观测功能通过初始权重sigmoid(−2)约0.119的弱统计连接参与注意力；连接先验可学习，并施加0.002的平均门值惩罚。连接权重是注意力logit的加性log先验，不是因果强度，也不是最终注意力占比。两个机理版本仅以验证集集成Pinball确定主模型；其余模型和不利结果全部保留。',
           '', '每个目标使用32维、2头注意力及分位数输出头；训练集拟合的线性响应锚点加深度残差输出中位数，softplus构建不交叉的上下分位数。目标工位整体遮蔽，连同其电压和有效性mask；不输入日期、序列号、维修记录、检测状态或目标派生量。输入按训练尺度截取到±15，目标不截断。',
           '', '**物理机理在本实现中决定信息路由和功能隔离，并非已标定的动力学方程约束。** WP3预测允许使用后续WP6，因此属于全部检测完成后的回溯复核，不能宣称提前预测。',
           '', '原方案中的制造前向路径与物理残差损失明确关闭，等待真实工艺/BOM和可辨识参数。创新仍需与强基线、消融及新增批次验证，不能把使用注意力本身作为创新证明。',
           '', '## 2 数据与实验隔离','', '| 分组 | 设备数 | 日期 |','|---|---:|---|']
    for s,info in meta['splits'].items():
        lines.append(f"| {s} | {info['devices']} | {', '.join(info['days'])} |")
    lines+=['', '共保留10,910台设备的首检，不沿用旧实验“必须五项电气量齐全”的筛选。重复设备不跨组；缺失目标不计损失。零值且状态0标为不可用；正值状态2保留，不将其自动视为健康或直接删除。状态本身不输入网络。WP4的单位和固定值含义未确认，排除核心训练。',
        '', '训练词表审计发现校准集168台产品码/型号组合未见于训练集。未学习的未知类别嵌入不能用于可靠预测，因此将这些设备标为超出支持范围并拒判，不计入校准阈值或校准性能。验证与测试未见此类未知组合；另有无有效目标的设备不评分。该规则在查看测试结果前记录。',
        '', '验证集仅一个日历日、测试集仅三个日历日，工况与产品组成漂移可能明显。测试数值属于本批数据的经验结果，不能作为跨厂泛化或受控误报率证明。与旧实验的划分和可用样本不同，不能直接比较旧MAE。',
        '', '## 3 真实调试与模型比较','', '自动检查覆盖：全部目标工位及禁用视图扰动不改变预测；线性锚点也无目标泄漏；分位数不交叉；梯度有限；小样本训练损失下降；保存权重后GPU重载预测一致。所有深度方案使用相同3个随机种子、学习率、轮数上限与早停规则。梯度提升树在验证集选择两种叶子数，不使用测试或维修交集调参。',
        '', '| 方法 | 验证Pinball | 测试标准化MAE | 测试Pinball | 测试候选数 | 经验联合覆盖率 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in result['metrics']:
        lines.append(f"| {labels[r['method']]} | {r['validation_macro_pinball']:.5f} | {r['test_macro_normalized_mae']:.5f} | {r['test_macro_pinball']:.5f} | {r['test_candidates']} | {r['test_empirical_joint_coverage']:.2%} |")
    lines+=['', '标准化尺度按训练集逐目标确定；A、Nm、mA不能直接相加比较。每台设备以可用目标的最大非一致分数联合校准，α固定0.05，严格大于阈值才列为候选。不存在已确认的健康校准集，因此候选比例不是假阳性率；时间漂移下也不宣称交换性保证。',
       '', '### 各物理目标的实际误差','', '| 方法 | 目标 | MAE（原单位） | RMSE（原单位） | Bias |','|---|---|---:|---:|---:|']
    for r in detail:
        if r['seed']=='ensemble' and r['split']=='test':
            lines.append(f"| {labels[r['method']]} | {r['target']} | {r['mae']:.5f} {r['unit']} | {r['rmse']:.5f} | {r['bias_prediction_minus_observed']:.5f} |")
    lines+=['', '### 有限样本下的优势判断','']
    primary=next(r for r in result['metrics'] if r['method']==result['primary_method'])
    lines.append('主模型由测试评价前锁定的验证选择确定：'+labels[result['primary_method']]+'。')
    for baseline in ['ridge','hist_gradient_boosting','dense_gradient_boosting','residual_mlp','dense_attention','no_anchor','mechanism_attention','soft_prior_attention']:
        if baseline==result['primary_method']:continue
        b=next(r for r in result['metrics'] if r['method']==baseline)
        improvement=(1-primary['test_macro_normalized_mae']/b['test_macro_normalized_mae'])*100
        interval=result['comparisons'][baseline]['day_cluster_bootstrap_95pct']
        lines.append(f"- 相对{labels[baseline]}，宏平均标准化MAE改善{improvement:.2f}%（负值表示更差）；按日聚类的设备平均误差差区间为[{interval[0]:.5f}, {interval[1]:.5f}]。仅3个测试日期，不作强显著性结论。")
    lines+=['', '全工位梯度提升树与软先验注意力使用相同的非目标工位信息。原梯度提升树、残差MLP、硬限制注意力和去锚点版本采用硬限制输入；去锚点仅对硬限制模型构成单因素消融，不能据此单独证明软先验模型的锚点增益。',
       '', '全部保留深度模型不及传统方法和机理约束无增益的结果。限矩和漏电缺少相关制造输入，硬限制版本只能依赖产品条件；软先验版本还可使用未经证实的跨功能统计联系。',
       '', '## 4 新模型异常与维修设备对应','',
       f"在{result['test_scored_devices']}台可评分测试设备中，新模型筛得{result['test_candidates']}台候选；维修字符串交集{result['test_repair_string_overlap']}台，月份表面相容{result['test_month_coherent_repair_overlap']}台。候选与维修字符串交集{result['candidate_repair_string_overlap']}台，其中月份表面相容{result['candidate_month_coherent_repair_overlap']}台。",
       '', '**身份仍未由企业正式确证，维修备件不等于确诊根因，未匹配维修也不等于健康。上述数字只表示记录检索对应，不能报告故障诊断准确率、精确率或召回率。** 新阈值仅由独立校准集确定，未根据维修命中调节。',
       '', f"候选中{sum(r['most_deviant_target'].startswith('WP7') for r in candidate_rows)}台由漏电通道主导，{sum(r['deviation_direction']=='below' for r in candidate_rows)}台主要低于参考区间，{sum(r['deviation_direction']=='above' for r in candidate_rows)}台主要高于参考区间。较低漏电不能直接解释为绝缘故障；测试模式、量程、接触状态和合格产品分布差异均需企业规程与复测确认。统计偏离不能直接写成工程不合格，也不能通过事后删除低值重算故障指标。",
       '', '| 匿名设备ID | 排序 | 分数 | 候选 | 月份核对 | 维修部件原文 |',
       '|---|---:|---:|---|---|---|']
    for r in repair_rows:
        lines.append(f"| {r['device_id'][-8:]} | {r['rank']} | {r['score']:.4f} | {'是' if r['candidate'] else '否'} | {r['manufacture_month_check']} | {r['repair_part_record']} |")
    lines+=['', '## 5 下一阶段与论文可写内容','',
       '现阶段可写：功能机理与字段有效性、无泄漏的分组遮蔽实现、硬限制到软先验的验证迭代、异质单位多目标分位数学习、缺测处理、独立校准、强基线和失败案例。制造原因的受约束反演仍需逐台关联的原装BOM、关键工序实测值、版本与工况、确诊拆检和维修前后复测。当前不能产生有事实依据的“调整某工艺参数”建议。',
       '', '应补充连续多个生产批次和日期，保证调参/校准/测试覆盖多日、多个型号；取得测试规程以解释状态0/2及WP4；对候选与非候选按预先规定的抽样方案复检，才能估计实际复核收益。',
       '', '## 6 复现与交付','',
       f"- 训练代码：`{(net.ROOT/'bosch_physics_network.py').as_posix()}`",
       f"- 评估代码：`{(net.ROOT/'evaluate_bosch_physics_network.py').as_posix()}`",
       f"- 模型、预处理、划分、训练曲线、GPU重载校验和完整逐目标结果：`{OUT.as_posix()}`",
       '- GPU Python：`python`；PyTorch 2.1.2+cu118，RTX 4060。',
       '- 原始数据与设备序列号不复制到对外报告；CSV使用匿名ID，维修原表行号供本地核查。',
       '', '![真实模型比较](真实模型比较.png)','', '![训练与校准](训练与异常校准.png)']
    (DELIVER/'真实算法实验与调试报告.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['freeze','select','evaluate']);args=ap.parse_args()
    if args.command=='freeze':freeze_protocol()
    elif args.command=='select':select_on_validation()
    else:
        assert (OUT/'experiment_protocol.json').exists(),'Freeze protocol before evaluation'
        assert (OUT/'primary_selection_validation_only.json').exists(),'Select primary on validation first'
        build_outputs()
