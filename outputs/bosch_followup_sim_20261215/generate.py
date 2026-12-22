"""Retrospective semi-synthetic WP7 scenarios. No simulated outcome is written to MES."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
A=ROOT/'outputs/bosch_research_20261215'
B=ROOT/'archive/experiments_history/thesis_experiments_20261026/bosch_mechanism_network'
OUT=D/'01_模拟专用'
F=D/'02_现场专用'
CFG=json.loads((D/'settings.json').read_text(encoding='utf8'))
SEED=CFG['seed']
L=['WP7LeakageCurrent1','WP7LeakageCurrent2']
PHASE=['同条件复测','更换测量环境复核','处置后复测']
READINGS=[f'{p}漏电{j}_mA' for p in PHASE for j in (1,2)]
FIELD=['身份已核','程序版本','量程与模式','实际电压_V','同条件已核','复测时间','复测事件号',*READINGS,
       '独立检查依据','处置记录','工程结论','结案证据号','核验人代号']

def save(frame,path):
    frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.6g')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inputs():
    files=[B/'data.npz',B/'model_metadata.json',A/'source_ranges_anonymous.npz',
           A/'statistical_candidates_anonymous.csv',A/'repeat_event_values_anonymous.csv']
    hashes={p.name:digest(p) for p in files}
    x=np.load(files[0],allow_pickle=False)
    meta=json.loads(files[1].read_text(encoding='utf8'))
    assert meta['targets'][-2:]==L and np.array_equal(x['ym'][:,3],x['ym'][:,4])
    ids=np.load(files[2],allow_pickle=False)['device_id']
    assert len(set(ids))==len(ids)==len(x['dates'])
    c=pd.read_csv(files[3],dtype={'device_id':str}).set_index('device_id')
    assert len(c)==117 and c.index.is_unique and not c.identity_or_fault_confirmed.any()
    data=pd.DataFrame({'设备键':ids,'日期':x['dates'],'型号':[t.split(' | ')[0] for t in x['types']],
                       '分区':x['split'],'可评分':x['ym'].any(1)&(x['cat']<len(meta['vocab']))})
    cols=['运行_A','空载_A','限矩_Nm','首检漏电1_mA','首检漏电2_mA']
    for i,t in enumerate(meta['targets']):
        data[cols[i]]=np.where(x['ym'][:,i],x['raw'][:,meta['fields'].index(t)],np.nan).astype(float).round(2)
    data['原队列']=np.where(data.设备键.isin(c.index),'候选','非候选')
    data['方向']=data.设备键.map(c.direction).fillna('无')
    data['通道']=data.设备键.map(c.dominant_target).fillna('无')
    test=data.loc[data.分区.eq('test')].copy()
    eligible=test[test.可评分 & test[cols[-1]].notna()].copy()
    assert (len(test),test.可评分.sum(),len(eligible),eligible.原队列.eq('候选').sum())==(2193,2187,2149,117)
    matched=eligible.set_index('设备键').loc[c.index]
    assert np.allclose(np.where(c.dominant_target.eq(L[0]),matched[cols[-2]],matched[cols[-1]]),c['observed'],atol=1e-5)
    assert np.array_equal(matched.日期,c.date) and np.array_equal(matched.型号,c['product'].str.split(' ').str[0])
    hist=pd.read_csv(files[4],dtype={'device_id':str})
    hist=hist[hist.usable & hist.parameter.isin(L) & (hist.event_time.str[:10]<test.日期.min())].copy()
    pv=hist.pivot(index=['device_id','event_rank'],columns='parameter',values='value')[L].dropna().reset_index()
    pair=pv[pv.event_rank.eq(0)].merge(pv[pv.event_rank.gt(0)].sort_values('event_rank').drop_duplicates('device_id'),on='device_id')
    assert len(pair)==91 and not set(pair.device_id)&set(test.设备键)
    delta=np.round(pair[[t+'_y' for t in L]].values-pair[[t+'_x' for t in L]].values,2)
    prod=pair.device_id.map(data.set_index('设备键').型号)
    source={}; audit=[]
    for product in sorted(eligible.型号.unique()):
        train=data.loc[data.分区.eq('train') & data.型号.eq(product),cols[-2:]].dropna().to_numpy()
        low,high=np.quantile(train,CFG['tail_quantiles'],axis=0)
        center=np.median(train,axis=0)
        core=train[((train>=low)&(train<=high)).all(1)]
        local=delta[prod.eq(product)]
        pool=local if len(local)>=CFG['min_product_pairs'] else delta
        noise=np.clip(pool,*np.quantile(pool,CFG['delta_winsor'],axis=0))-np.median(pool,axis=0)
        source[product]=(low,high,core,noise)
        for k in (0,1):
            audit.append([product,L[k],len(train),low[k],center[k],high[k],len(local),len(pool),np.median(pool[:,k]),np.quantile(abs(pool[:,k]),.9)])
    save(pd.DataFrame(audit,columns=['型号','通道','训练有效台数','P05_mA','中位_mA','P95_mA','同型历史配对','实际使用配对','原始差中位_mA','绝对差P90_mA']),OUT/'历史约束.csv')
    missing=test[test[cols[-1]].isna()].groupby(['日期','型号','可评分']).size().reset_index(name='未模拟台数')
    save(missing,OUT/'缺失分母.csv')
    return eligible,source,hashes

def field_frame(base):
    rng=np.random.default_rng(SEED+71)
    rows=[]
    for _,group in base.groupby(['型号','日期']):
        cases=group[group.原队列.eq('候选')]
        controls=group[group.原队列.eq('非候选')]
        if len(cases):
            rows.extend([cases,controls.loc[rng.choice(controls.index,len(cases),replace=False)]])
    g=pd.concat(rows).sample(frac=1,random_state=SEED).reset_index(drop=True)
    assert len(g)==g.设备键.nunique()==234
    key=g[['设备键','日期','型号','原队列','通道','方向','首检漏电1_mA','首检漏电2_mA']]
    blind=g[['设备键','日期','型号']].copy()
    blind.insert(0,'来源','FIELD')
    for name in FIELD: blind[name]=''
    for df,name in [(key,'分析员分组表.csv'),(blind,'现场空白模板.csv')]:
        path=F/name
        if path.exists():
            if path.read_text(encoding='utf-8-sig').splitlines()!=df.to_csv(index=False,float_format='%.6g').splitlines():
                raise ValueError(f'保护已有现场文件，请在新目录生成 {path}')
        else: save(df,path)

def resample(base,src,rng):
    groups=['型号','日期','原队列','通道','方向']
    ids=np.concatenate([rng.choice(g.index,len(g),replace=True) for _,g in base.groupby(groups)])
    rng.shuffle(ids)
    q=base.loc[ids].drop(columns=['设备键','分区','可评分']).reset_index(drop=True)
    x=q[['首检漏电1_mA','首检漏电2_mA']].to_numpy()
    n=len(x); mask=np.zeros_like(x,bool); typical=np.zeros((3,n,2));noise=np.zeros_like(typical)
    for product,(lo,hi,core,pool) in src.items():
        i=np.where(q.型号.to_numpy()==product)[0]
        mask[i]=(x[i]<lo)|(x[i]>hi)
        typical[:,i]=core[rng.integers(len(core),size=(3,len(i)))]
        noise[:,i]=pool[rng.integers(len(pool),size=(3,len(i)))]
    q['训练尾部']=mask.any(1).astype(int)
    q['日期']=q['日期'].map({d:f'D{i+1}' for i,d in enumerate(sorted(q.日期.unique()))})
    return q,x,mask,typical,noise,rng.random((9,n))

def simulate(x,mask,typical,noise,u,weights):
    # 只读取双路值、按训练分位数确定的尾部标记和随机数，不读模型分数或队列。
    pr=np.where(mask.any(1)[:,None],weights,CFG['background'])
    assert np.allclose(pr.sum(1),1) and (pr>=0).all()
    state=(u[0,:,None]>=pr.cumsum(1)[:,:3]).sum(1)
    a=CFG['assumed']
    ok=[v<a[key] for v,key in zip(u[1:],['identity_available','conditions_available','repeat_available','cross_check_available','inspection_available','action_recorded','post_available','post_recovery'])]
    ident=ok[0]; config=ident&ok[1]; rep=config&ok[2]; cross=rep&ok[3]; inspect=cross&ok[4]
    action=inspect&np.isin(state,[1,3])&ok[5]; post=action&ok[6]; recovery=post&ok[7]
    # 两通道成对取样。稳定分支围绕初值波动，解除偏移则重抽该型号中间区域读数。
    reset=np.stack([state==0,state<=1,recovery])
    readings=np.where(reset[:,:,None],typical,x[None,:,:])+noise
    readings=np.maximum(0,readings.round(2))
    readings[~np.stack([rep,cross,post])]=np.nan
    evidence=np.choose(state,['无独立异常线索','测量条件差异','稳定差异未见产品异常','产品侧异常线索'])
    verdict=np.select([~ident,~config,~rep,~cross,~inspect,inspect&(state==0),inspect&(state==2),~action,~post,~recovery,state==1],
        ['身份待核','条件不全','缺复测','缺交叉复核','缺独立检查','波动复核完成','稳定差异复核完成','缺处置','缺处置后复测','处置后待查','测量条件复核完成'],default='产品侧处置完成')
    done=np.isin(verdict,['波动复核完成','稳定差异复核完成','测量条件复核完成','产品侧处置完成'])
    return state,readings,ident,config,inspect,evidence,action,verdict,done

def main():
    OUT.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
    base,src,hashes=inputs()
    field_frame(base)
    stats=[]; cases=[]; truths=[]; events=[]; replay=[]
    rng=np.random.default_rng(SEED)
    for repeat in range(CFG['repetitions']):
        q,x,mask,typical,noise,u=resample(base,src,rng)
        arm=q.原队列.to_numpy()=='候选'
        ii=np.flatnonzero(arm)
        jj=np.where(q.通道.to_numpy()[ii]==L[0],0,1)
        below=q.方向.to_numpy()[ii]=='below'
        limits=np.array([src[p][0 if low else 1][k] for p,low,k in zip(q.型号.to_numpy()[ii],below,jj)])
        for name,weights in CFG['tail_scenarios'].items():
            state,reads,ident,config,inspect,evidence,action,verdict,done=simulate(x,mask,typical,noise,u,weights)
            v=reads[:2,ii,jj]
            paired=np.isfinite(v).all(0)
            same,cross=np.where(below,v<limits,v>limits)&paired
            replay.append(['SIMULATED',name,repeat+1,paired.sum(),same.sum(),(same&cross).sum(),(same&~cross).sum()])
            assert np.all(~done | inspect) and np.all(~action | inspect)
            for label,g in [('候选',arm),('非候选',~arm)]:
                stats.append([name,repeat+1,label,g.sum(),(g&(state==3)).sum(),(g&np.isfinite(reads[0,:,0])).sum(),(g&action).sum(),(g&done).sum(),(g&~done).sum(),(g&done&(state==3)).sum()])
            if repeat: continue
            keys=[f'SIM-{name[:2]}-{i:05d}' for i in range(1,len(q)+1)]
            first=q.copy(); first.insert(0,'模拟编号',keys); first.insert(0,'情景',name); first.insert(0,'来源','SIMULATED')
            first.rename(columns={'日期':'原日期层','原队列':'抽样层','通道':'源主导通道','方向':'源偏离方向'},inplace=True)
            cases.append(first)
            t=first.iloc[:,:3].copy()
            t['假设状态']=np.take(CFG['state_order'],state)
            truths.append(t)
            e=first.iloc[:,:3].copy()
            e['模拟身份可核']=ident.astype(int);e['模拟条件可核']=config.astype(int)
            for k,col in enumerate(READINGS): e[col]=reads[k//2,:,k%2]
            e['模拟独立检查']=np.where(inspect,evidence,'未取得')
            e['模拟处置']=np.where(action,np.where(state==1,'测量条件调整','产品侧处理'),'无记录')
            e['模拟进度']=verdict; e['模拟完成']=done.astype(int)
            events.append(e)
    for data,file in [(cases,'01_首检输入'),(events,'02_复核与处置'),(truths,'03_假设状态_禁止作输入')]:
        save(pd.concat(data),OUT/(file+'.csv'))
    out=pd.DataFrame(stats,columns=['情景','重复','抽样层','台数','假设产品侧异常','取得复测','处置','完成','未决','产品侧处置完成'])
    out.insert(0,'来源','SIMULATED')
    save(out,OUT/'04_重复模拟.csv')
    summary=out.groupby(['来源','情景','抽样层'])[['台数','假设产品侧异常','取得复测','处置','完成','未决','产品侧处置完成']].mean().round(2)
    quant=out.groupby(['来源','情景','抽样层'])['产品侧处置完成'].quantile([.05,.95],interpolation='nearest').unstack()
    summary=summary.join(quant.rename(columns={.05:'完成产品处置P05',.95:'完成产品处置P95'}))
    save(summary.reset_index(),OUT/'05_模拟均值与波动.csv')
    replay=pd.DataFrame(replay,columns=['来源','情景','重复','两次后测均可用','同向尾部复现','更换环境仍复现','更换环境不再复现'])
    save(replay,OUT/'07_复测判据重复明细.csv')
    avg=replay.drop(columns='重复').groupby(['来源','情景']).mean().round(2)
    save(avg.reset_index(),OUT/'08_复测判据模拟均值.csv')
    print(avg.to_string())
    (OUT/'provenance.json').write_text(json.dumps({'source_hashes':hashes,'config':CFG,'generator_sha256':digest(Path(__file__)),'unit':'simulated device','field_confirmations_created':0,'numpy':np.__version__,'pandas':pd.__version__},ensure_ascii=False,indent=2),encoding='utf8')
    print(summary.to_string())

if __name__=='__main__': main()
