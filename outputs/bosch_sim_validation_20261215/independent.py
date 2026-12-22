"""Independent review, no imports from original generator, no change to original records."""
import pandas as pd,numpy as np,json,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
A=D.parent/'bosch_research_20261215'
S=D.parent/'bosch_followup_sim_20261215'
O=S/'01_模拟专用'
B=D.parents[1]/'archive/experiments_history/thesis_experiments_20261026/bosch_mechanism_network'
def csv(name): return pd.read_csv(next(O.glob(name+'*.csv')))
def save(df,name): df.to_csv(D/name,index=False,encoding='utf-8-sig',float_format='%.6f')
out={}
with np.load(B/'data.npz') as d:
    a={k:d[k] for k in d.files}
meta=json.loads((B/'model_metadata.json').read_text('utf8'))
ids=np.array([hashlib.sha256(('bosch-device-v1:'+str(t)).encode()).hexdigest()[:24] for t in a['serial']])
m=a['ym']
valid=m.any(1)&(a['cat']<len(meta['vocab']))
test=(a['split']=='test')&valid
cal=(a['split']=='calibration')&valid
mask=test&m[:,3]&m[:,4]
P=np.stack([np.load(B/f'soft_prior_attention_seed{seed}_pred.npz')['pred'] for seed in range(20261026,20261029)]).mean(0)
err=np.maximum(0,np.maximum(P[:,:,0]-a['y'],a['y']-P[:,:,2]))
score=np.where(m,err,-np.inf).max(1)
k=math.ceil(.95*(cal.sum()+1))
cut=np.sort(score[cal])[k-1]
flag=test&(score>cut)
cand=pd.read_csv(A/'statistical_candidates_anonymous.csv').set_index('device_id')
assert set(ids[flag])==set(cand.index)
ci=np.flatnonzero(flag); cj=np.where(m,err,-np.inf).argmax(1)[ci]
assert np.array_equal(cand.loc[ids[flag]].dominant_target,np.array(meta['targets'])[cj])
dirlow=a['y'][ci,cj]<P[ci,cj,0]
assert np.array_equal(cand.loc[ids[flag]].direction,np.where(dirlow,'below','above'))
out['freeze']=[int(x) for x in [cal.sum(),k,test.sum(),mask.sum(),flag.sum(),dirlow.sum()]]+[float(cut)]
X=a['raw'][:,[meta['fields'].index(t) for t in meta['targets']]].astype(float).round(2)
X[~m]=np.nan
prod=np.array([s.split(' ')[0] for s in a['types']])
r=pd.read_csv(A/'repeat_event_values_anonymous.csv')
L=meta['targets'][-2:]
r=r[r.usable&r.parameter.isin(L)].pivot(index=['device_id','event_rank','event_time'],columns='parameter',values='value').dropna().reset_index()
r=r[r.event_rank.eq(0)].merge(r[r.event_rank.gt(0)].drop_duplicates('device_id'),on='device_id')
before=r.event_time_y.str[:10]<'2025-08-26'
diff=(r[[t+'_y' for t in L]].values-r[[t+'_x' for t in L]].values).round(2)
idx=pd.Index(ids).get_indexer(r.device_id)
assert (idx>=0).all()
out['paired']=[int(before.sum()),int((~before).sum()),int(flag[idx].sum())]
out['raw_diff_abs_median_p90']={part:np.quantile(abs(diff[sel]),[.5,.9],axis=0).tolist() for part,sel in [('before',before),('test',~before)]}
tail=np.zeros(len(X),bool); pools={}
for code in np.unique(prod[mask]):
    train=X[(prod==code)&(a['split']=='train')&m[:,3]&m[:,4],3:]
    lo,hi=np.quantile(train,[.05,.95],axis=0)
    tt=(prod==code)&mask
    tail[tt]=((X[tt,3:]<lo)|(X[tt,3:]>hi)).any(1)
    g=diff[before & (prod[idx]==code)]
    if len(g)<20: g=diff[before]
    pools[code]=(train,g)
out['tail_candidates_controls']=[int((tail&sel).sum()) for sel in (flag,mask&~flag)]
out['history_tail_count']=int(tail.sum())
out['historical_support']=[]
pool_first=X[idx[before],3:]
out['outside_all_history']=int(sum(not pool_first[:,j-3].min()<=X[i,j]<=pool_first[:,j-3].max() for i,j in zip(ci,cj)))
out['history_ranges']=np.round(np.array([pool_first.min(0),pool_first.max(0)]),3).tolist()
out['test_pairs_candidates']=int(flag[idx[~before]].sum())
out['actual_candidate_pre_post']=[r.loc[flag[idx],v].tolist() for v in [L[0]+'_x',L[0]+'_y']]
out['repeat_tail_counts']=[]
for prior in [True,False]:
    cases=idx[before==prior]
    n=initial=still=0
    for i,j in enumerate(cases):
        b=X[(a['split']=='train')&(prod==prod[j])&m[:,3]&m[:,4],3:]
        if len(b)==0: continue
        lo,hi=np.quantile(b,[.05,.95],axis=0)
        v0=X[j,3:]
        v1=v0+diff[before==prior][i]
        v1=v1.round(2)
        n+=1
        initial+=int(((v0<lo)|(v0>hi)).any())
        still+=int((((v0<lo)&(v1<lo))|((v0>hi)&(v1>hi))).any())
    out['repeat_tail_counts'].append([n,initial,still])
for code in pools:
    hist=idx[before & (prod[idx]==code)]
    val=X[hist,3:]
    sel=(prod[ci]==code)
    xx=X[ci[sel],cj[sel]]
    below=xx<val.min(0)[cj[sel]-3]
    above=xx>val.max(0)[cj[sel]-3]
    out['historical_support'].append([code,len(hist),int(sel.sum()),int((below|above).sum())])
first,e,t=map(csv,['01','02','03'])
multi=first.merge(e).merge(t)
g=first.iloc[:2149]
out['unique_first']=len(g.drop_duplicates(subset=list(first.columns[3:])))
out['shared_across_all']=all(g.iloc[:,3:].reset_index(drop=True).equals(u.iloc[:,3:].reset_index(drop=True)) for _,u in first.groupby('情景'))
out['distinct_inspection_by_state']=multi[multi.模拟独立检查!='未取得'].groupby('假设状态').模拟独立检查.nunique().to_dict()
out['inspection_rows']=int(multi.模拟独立检查.ne('未取得').sum())
out['stage']=pd.crosstab(multi.假设状态,multi.模拟独立检查).to_dict()
form=pd.read_csv(S/'02_现场专用/分析员分组表.csv')
assert set(form.loc[form.原队列.eq('候选'),'设备键'])==set(ids[flag])
assert set(form.loc[form.原队列.eq('非候选'),'设备键'])<=set(ids[mask&~flag])
assert form.设备键.nunique()==234
out['matched_sampling']=[]
for code,date in sorted(set(zip(prod[mask],a['dates'][mask]))):
    hh=(prod==code)&(a['dates']==date)
    n=int((hh&mask&~flag).sum())
    nc=int((hh&flag).sum())
    chosen=len(form[(form.型号==code)&(form.日期==date)&(form.原队列=='非候选')])
    assert nc==chosen
    out['matched_sampling'].append([code,date,n,chosen])
replay=csv('07')
rows=[]
for name,h in replay.groupby('情景'):
    row=[name]
    for v in h.columns[3:]:
        x=h[v].values
        row.extend([x.mean(),x.std(ddof=1)/np.sqrt(len(x)),np.quantile(x,.05),np.quantile(x,.95)])
    rows.append(row)
save(pd.DataFrame(rows,columns=['情景']+[f'{x}_{s}' for x in replay.columns[3:] for s in ['均值','蒙特卡洛标准误','P05','P95']]),'recheck.csv')
match=replay.pivot(index='重复',columns='情景',values='同向尾部复现').iloc[:,2:]
out['identical_S2_S3_rounds']=int((match.iloc[:,0]==match.iloc[:,1]).sum())
# New random stream, 2000 replicates, keep all 117 original candidates once per replicate.
# Only dominant marginal is needed for the descriptive endpoint. Paired scenario contrasts.
N=2000
rng=np.random.default_rng(63165); shape=(N,len(ci))
u,v,w=rng.random((3,*shape)); eps=rng.random((2,*shape)); draws=rng.random((2,*shape))
xx=X[ci,cj]
def run(q=.05,limit=.05,persist=.0,release=.0,availability=.95*.9*.85*.8,scale=1,allpool=False):
    # vary the observable threshold only; original latent state definition kept fixed
    th=np.zeros(len(ci)); typical=np.zeros_like(draws); noise=np.zeros_like(eps)
    for code,(train,g) in pools.items():
        if allpool:g=diff[before]
        low,high=np.quantile(train,[.05,.95],axis=0)
        core=train[((train>=low)&(train<=high)).all(1)]
        gg=np.clip(g,*np.quantile(g,[limit,1-limit],axis=0))-np.median(g,axis=0)
        for j in range(2):
            h=(prod[ci]==code)&(cj==3+j)
            th[h]=np.where(dirlow[h],*np.quantile(train[:,j],[q,1-q]))
            typical[:,:,h]=core[(draws[:,:,h]*len(core)).astype(int),j]
            noise[:,:,h]=gg[(eps[:,:,h]*len(gg)).astype(int),j]*scale
    stats=[]
    for name,p in [('S2',[.15,.80,.95]),('S3',[.15,.30,.65])]:
        cuts=np.where(tail[ci,None],p,[.8,.88,.98])
        state=(u[:,:,None]>=cuts).sum(2)
        reset=(state==0)|((state==1)&(w>=persist))|((state>=2)&(w<release))
        vals=(np.where(np.stack([state==0,reset]),typical,xx)+noise).round(2).clip(min=0)
        same,cross=np.where(dirlow,vals<th,vals>th)
        first=(v<availability)&same
        both=first&cross
        stats.extend([first.sum()/N,both.sum()/N,both.sum()/first.sum()])
    return stats+[(stats[5]-stats[2])*100]
settings={'独立复算':{},'测量偏移保留50%':dict(persist=.5),'测量偏移保留100%':dict(persist=1.),'产品差异消失50%':dict(release=.5),'两类均有50%持续':dict(release=.5,persist=.5),'反向压力测试':dict(release=.8,persist=.8),'尾部判据1%':dict(q=.01),'尾部判据10%':dict(q=.10),'取消缩尾':dict(limit=0),'扰动加倍':dict(scale=2),'统一91对扰动':dict(allpool=True),'仅20%复核可用':dict(availability=.2)}
ss=pd.DataFrame([[label,*run(**kw)] for label,kw in settings.items()],columns=['条件','S2复现','S2持续','S2持续比','S3复现','S3持续','S3持续比','持续比差_百分点'])
save(ss,'sensitivity.csv')
print(ss.to_string(index=False))
print(json.dumps(out,ensure_ascii=False))
(D/'independent.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
