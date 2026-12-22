from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
D=Path(__file__).resolve().parent
A=D.parent/'bosch_research_20261215'
B=D.parents[1]/'archive/experiments_history/thesis_experiments_20261026/bosch_mechanism_network'
V1=D.parent/'bosch_followup_sim_20261215'
cfg=json.loads((D/'protocol.json').read_text(encoding='utf-8-sig'))
R=D/'results'
F=D/'field'
S=D/'simulation'
def save(df,path):
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.10g')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,dtype={'product':str,'device_id':str})
L=['WP7LeakageCurrent1','WP7LeakageCurrent2']
def load():
    with np.load(B/'data.npz',allow_pickle=False) as z:
        raw=z['raw'];ym=z['ym']; dates=z['dates'];types=z['types']; split=z['split'];cat=z['cat']
    with np.load(A/'source_ranges_anonymous.npz') as z: keys=z['device_id']
    meta=json.loads((B/'model_metadata.json').read_text(encoding='utf8'))
    x=pd.DataFrame({'device_id':keys,'day':dates,'product':[s.split()[0] for s in types],'split':split,'supported':cat<len(meta['vocab'])})
    for j,col in enumerate(['run_A','idle_A','torque_Nm','x1','x2']):
        x[col]=np.where(ym[:,j],raw[:,meta['fields'].index(meta['targets'][j])],np.nan).astype(float).round(2)
    c=read(A/'statistical_candidates_anonymous.csv').set_index('device_id')
    x['arm']=np.where(x.device_id.isin(c.index),'flag','control')
    x['index_channel']=x.device_id.map(c.dominant_target).map({L[0]:1,L[1]:2}).fillna(0).astype(int)
    x['direction']=x.device_id.map(c.direction).fillna('NA_control')
    p=read(A/'repeat_event_values_anonymous.csv')
    p=p[p.usable&p.parameter.isin(L)].pivot(index=['device_id','event_rank','event_time'],columns='parameter',values='value').dropna().reset_index()
    a=p[p.event_rank.eq(0)].rename(columns={L[0]:'a',L[1]:'b','event_time':'first'})
    b=p[p.event_rank.gt(0)].sort_values('event_rank').drop_duplicates('device_id').rename(columns={L[0]:'y1',L[1]:'y2','event_time':'later'})
    pairs=a.merge(b,on='device_id',validate='1:1').merge(x,on='device_id',validate='1:1').sort_values('later')
    assert (pairs.later>pairs['first']).all() and (pairs['first'].str[:10]==pairs.day).all()
    assert np.allclose(pairs[['x1','x2']],pairs[['a','b']],atol=1e-5)
    pairs[['y1','y2']]=pairs[['y1','y2']].round(2)
    hist=pairs[pairs.later.str[:10]<cfg['cut']].reset_index(drop=True)
    late=pairs[pairs.day>=cfg['cut']].reset_index(drop=True)
    pool=x[x.split.eq('test')&x.supported].dropna(subset=['x1','x2']).sort_values('device_id').reset_index(drop=True)
    tr=x[x.split.eq('train')].dropna(subset=['x1','x2'])
    assert (len(hist),len(late),len(pool),pool.arm.eq('flag').sum())==(91,9,2149,117)
    assert set(pool.device_id).isdisjoint(hist.device_id) and set(late.device_id)<=set(pool.device_id)
    return tr,pool,hist,late

def xy(df):return df[['x1','x2']].to_numpy()
def y(df):return df[['y1','y2']].to_numpy()
def forecast(h,x,prod,params):
    if params=='guard':
        # Post-hoc sensitivity only. Interpolation requires enough paired
        # support from this product AND both coordinates inside its box.
        a=xy(h[h['product']==prod])
        inside=len(a)>=20 and (x>=a.min(0)).all() and (x<=a.max(0)).all()
        params=cfg['presets']['near_level' if inside else 'pooled']
    bw,bonus,shrink=params
    dist=np.linalg.norm(xy(h)-x,axis=1)
    w=np.where(h['product'].to_numpy()==prod,float(bonus),1.)
    if bw:w/=1+(dist/bw)**2
    w/=w.sum()
    support=np.maximum(0,y(h)+(1-shrink)*(x-xy(h))).round(2)
    return support,w
def score(z,w,obs):
    # Exact weighted energy score for a finite bivariate distribution.
    diff=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=-1)
    es=(w*np.linalg.norm(z-obs,axis=-1)).sum()-.5*(diff*w[None,:]*w[:,None]).sum()
    order=np.argsort(z,axis=0)
    cdf=np.take_along_axis(np.broadcast_to(w[:,None],z.shape),order,axis=0).cumsum(0)
    q=np.array([z[order[(cdf>=q).argmax(0),[0,1]],[0,1]] for q in [.05,.50,.95]])
    return [es,*abs(q[1]-obs),*((obs>=q[0])&(obs<=q[2])).astype(int),*(q[2]-q[0])]
def evaluate(tr,hist,late):
    rows=[]; candidates=cfg['presets']
    def trial(g,stage,models):
        for num,row in enumerate(g.itertuples()):
            h=hist[hist.later.str[:10]<row.day]
            if len(h)<cfg['min_history']:continue
            assert row.device_id not in set(h.device_id)
            x=np.array([row.x1,row.x2]);obs=np.array([row.y1,row.y2])
            for name in models:
                if name=='unchanged': z,w=x[None,:],np.ones(1)
                else:z,w=forecast(h,x,row.product,candidates.get(name,'guard'))
                rows.append([stage,row.day,num,len(h),name,*score(z,w,obs)])
    trial(hist,'earlier_forward',['unchanged',*candidates])
    cols=['stage','date','case_no','n_train','method','energy_mA','mae1','mae2','cov1','cov2','width1','width2']
    dd=pd.DataFrame(rows,columns=cols)
    best=dd[dd.method.isin(candidates)].groupby('method').energy_mA.mean().idxmin()
    trial(hist,'earlier_forward',['guard_posthoc'])
    trial(late,'late_replay',['unchanged',*candidates,'guard_posthoc'])
    df=pd.DataFrame(rows,columns=cols)
    save(df,R/'forecast_details.csv')
    agg=df.groupby(['stage','method'])[cols[5:]].mean()
    agg['n']=df.groupby(['stage','method']).size()
    save(agg.reset_index(),R/'forecast_scores.csv')
    print(agg.round(4).to_string(),best)
    return best

def reference(tr,pool,hist):
    a=[]; audit=[]
    for prod,g in pool.groupby('product'):
        t=xy(tr[tr['product']==prod]); h=xy(hist[hist['product']==prod])
        lo,med,hi=np.quantile(t,[.05,.5,.95],axis=0)
        a.append([prod,len(t),len(h),*lo,*med,*hi])
        for row in g.itertuples():
            ch=row.index_channel-1
            if ch<0:continue
            obs=[row.x1,row.x2][ch]
            audit.append([prod,ch+1,int(not h[:,ch].min()<=obs<=h[:,ch].max()),int(not xy(hist)[:,ch].min()<=obs<=xy(hist)[:,ch].max())])
    ref=pd.DataFrame(a,columns=['product','n_train','n_pairs','low1','low2','med1','med2','high1','high2'])
    save(ref,R/'training_reference.csv')
    audit=pd.DataFrame(audit,columns=['product','channel','outside_local','outside_global'])
    save(audit.groupby(['product','channel']).agg(n=('channel','size'),outside_local=('outside_local','sum'),outside_global=('outside_global','sum')).reset_index(),R/'support.csv')
    return ref
if __name__=='__main__':
    t,p,h,l=load();evaluate(t,h,l);reference(t,p,h)
