"""Conditional measurement replay followed by a separate structural stress experiment."""
import numpy as np,pandas as pd,json
from data import D,R,S,F,A,B,V1,cfg,xy,forecast,load,save,evaluate,reference,sha
def history_arrays(pool,h,ref,method):
    x=xy(pool); n=len(x)
    ref=ref.set_index('product').loc[pool['product']]
    lo=ref[['low1','low2']].to_numpy(); hi=ref[['high1','high2']].to_numpy()
    med=ref[['med1','med2']].to_numpy()
    # Smooth tail enrichment saturates at 3 times the half-range.
    radius=np.max(abs(x-med)/np.maximum(.02,np.where(x<med,med-lo,hi-med)),axis=1)
    risk=np.clip((radius-1)/2,0,1)
    vals=[];cdf=[];weak=[]
    for a,p in zip(x,pool['product']):
        v,w=forecast(h,a,p,method)
        vals.append(v);cdf.append(w.cumsum()); local=xy(h[h['product']==p])
        weak.append(len(local)<20 or (a<local.min(0)).any() or (a>local.max(0)).any())
    delta=h[['y1','y2']].to_numpy()-xy(h)
    # A sensitivity assumption, not a measured instrument variance.
    noise=(np.clip(delta,*np.quantile(delta,[.1,.9],axis=0))-np.median(delta,axis=0))/np.sqrt(2)
    return dict(x=x,med=med,lo=lo,hi=hi,weak=np.array(weak),risk=risk,values=np.stack(vals),cdf=np.stack(cdf),noise=noise)
def uniforms(H,n,seed):
    rng=np.random.default_rng(seed)
    N=len(H['x']);m=n*N
    i=np.tile(np.arange(N),n)
    draw=rng.random((n,N)); k=np.zeros((n,N),dtype=int)
    for j,f in enumerate(H['cdf']):k[:,j]=np.searchsorted(f,draw[:,j])
    obs=H['values'][i,k.ravel()]
    err=H['noise'][rng.integers(len(H['noise']),size=(3,m))]
    return dict(idx=i,obs=obs,offset=obs-H['med'][i],eps=err,u=rng.random((m,28)),med=H['med'][i],risk=H['risk'][i],lo=H['lo'][i],hi=H['hi'][i],x=H['x'][i])
def latent(r,scenario):
    pr=np.array(cfg['background'])+(np.array(cfg['scenarios'][scenario])-cfg['background'])*r['risk'][:,None]
    f=r['u'][:,:3]<pr
    # Product-side contribution, environment, contact and stable benign variation.
    v=f*(.4+r['u'][:,3:6])
    stable=.1+.4*r['u'][:,6:7]
    mix=v/(v.sum(1,keepdims=True)+stable)
    components=r['offset'][:,None,:]*mix[:,:,None]
    return f,components
def stages(r,f,comp,b):
    u=r['u'];med=r['med'];err=r['eps']*b['noise']
    def quant(x):return np.maximum(0,x.round(2))
    persistent=u[:,7:10]<[b['persist_product'],b['persist_environment'],b['persist_contact']]
    cross=quant(r['obs']-(comp*~persistent[:,:,None]).sum(1)+err[0])
    known=u[:,10]<b['identity']
    rep=known&(u[:,11]<b['conditions'])&(u[:,12]<b['retest'])
    both=rep&(u[:,13]<b['cross']*(1-b['missing_risk']*f[:,0]))
    exam=both&(u[:,14]<b['inspection'])
    unclear=(u[:,15:18]<b['ambiguous'])|~exam[:,None]
    # Independent random errors on three tests. Actions depend on observations only.
    test=np.where(unclear,-1,(u[:,18:21]<np.where(f,b['sensitivity'],1-b['specificity'])).astype(int))
    pos=test==1
    act=(u[:,21]<b['record'])&pos.any(1)
    actions=pos&act[:,None]
    measured=act&(u[:,22]<b['after'])
    follow=measured&(u[:,23]<b['followup'])
    eff=np.select([u[:,24]<b['strong'],u[:,24]<b['strong']+b['partial']],[.95,.45],default=0.)
    reduction=(comp*actions[:,:,None]).sum(1)*eff[:,None]
    relapse=(u[:,25]<b['relapse'])&(actions&f).any(1)&(eff>0)
    post=quant(r['obs']-reduction+err[1])
    later=quant(r['obs']-reduction*(1-relapse[:,None])+err[2])
    visible=lambda a,m:np.where(m[:,None],a,np.nan)
    return dict(rep=rep,both=both,exam=exam,retest=visible(r['obs'],rep),cross=visible(cross,both),test=test,act=act,actions=actions,post=visible(post,measured),follow=visible(later,follow),eff=eff,relapse=relapse,measured=measured,tracked=follow)
def same(r,read):
    return (((r['x']<r['lo'])&(read<r['lo']))|((r['x']>r['hi'])&(read>r['hi'])))
def stats(r,f,s,n,channel):
    i=np.arange(len(f));j=np.tile(channel,n)
    rep=same(r,s['retest'])[i,j]&s['both']; keep=rep&same(r,s['cross'])[i,j]
    # Blind referral rules. Only common cases with all three readable tests.
    available=(s['test']>=0).all(1)
    blind=s['test'][:,0]==1
    postin=((s['post']>=r['lo'])&(s['post']<=r['hi'])).all(1)
    again=((s['follow']<r['lo'])|(s['follow']>r['hi'])).any(1)
    a=dict(pair=s['both'],repeat=rep,persistent=keep,inspected=s['exam'],readable=available,
        product=f[:,0],multiple=(f.sum(1)>1),action=s['act'],off_target=(s['actions']&~f).any(1),
        post=s['measured'],tracked=s['tracked'],in_then_out=s['tracked']&postin&again,
        eligible_pos=available&f[:,0],eligible_neg=available&~f[:,0])
    for name,rule in [('repeat',rep),('cross',keep),('test',blind),('combined',blind&keep)]:
        a[name+'_tp']=available&rule&f[:,0]
        a[name+'_fp']=available&rule&~f[:,0]
    return {k:v.reshape(n,-1).sum(1) for k,v in a.items()}
def snapshots(pool,H):
    N=len(pool);r=uniforms(H,1,[cfg['seed'],0])
    ids=np.array([f'SIM2-{i+1:05d}' for i in range(N)])
    key=pd.DataFrame(dict(source='SIMULATED',unit=ids))
    first=key.join(pool[['product','run_A','idle_A','torque_Nm','x1','x2']])
    first['period']=pool.day.map(dict(zip(sorted(pool.day.unique()),['D1','D2','D3'])))
    save(first,S/'01_inputs.csv')
    split=key.join(pool[['arm','index_channel','direction']]);split['limited_support']=H['weak']
    save(split,S/'02_evaluation_only.csv')
    allobs=[];alltruth=[]
    for name in cfg['scenarios']:
        f,c=latent(r,name);s=stages(r,f,c,cfg['baseline'])
        obs=key.copy();obs['scenario']=name;t=obs.copy()
        for k in ['retest','cross','post','follow']:
            for j in range(2):obs[k+str(j+1)]=s[k][:,j]
        for j,label in enumerate(['product','environment','contact']):
            t[label+'_latent']=f[:,j].astype(int)
            obs[label+'_screen']=np.where(~s['exam'],'not_observed',np.take(['negative','positive','uncertain'],s['test'][:,j]))
            obs[label+'_action']=s['actions'][:,j].astype(int)
        t['latent_relapse']=s['relapse'].astype(int)
        t['assigned_response']=np.where((s['actions']&f).any(1),s['eff'],np.nan)
        obs['progress']=np.select([~s['rep'],~s['both'],~s['exam'],s['tracked'],s['measured'],s['act'],(s['test']<0).any(1)],
            ['missing_repeat','missing_cross','missing_exam','followup_recorded','post_recorded','missing_post','inconclusive'],default='no_action_record')
        allobs.append(obs);alltruth.append(t)
    save(pd.concat(allobs),S/'03_observed_stages.csv');save(pd.concat(alltruth),S/'04_latent_for_simulation_only.csv')
    save(pd.concat(allobs).merge(split[split.arm=='flag'],on=['unit','source']),S/'05_flagged_paths.csv')
def experiment(pool,h,ref,best):
    support=history_arrays(pool,h,ref,'guard')
    snapshots(pool,support)
    ci=pool.arm.eq('flag').to_numpy()
    channel=pool.loc[ci,'index_channel'].to_numpy()-1
    sub=pool.loc[ci].reset_index(drop=True)
    rows=[]
    for mode,method in [('guard_posthoc','guard'),('forward_selected',cfg['presets'][best]),('pooled',cfg['presets']['pooled'])]:
        H=history_arrays(sub,h,ref,method)
        for chunk in range(0,cfg['replicates'],200):
            n=min(200,cfg['replicates']-chunk)
            r=uniforms(H,n,[cfg['seed'],1,chunk])
            for name in cfg['scenarios']:
                f,c=latent(r,name)
                for variant,delta in cfg['stress'].items():
                    if mode!='guard_posthoc' and variant!='default':continue
                    result=stats(r,f,stages(r,f,c,cfg['baseline']|delta),n,channel)
                    rows.append(pd.DataFrame(dict(source='SIMULATED',mode=mode,scenario=name,variant=variant,run=np.arange(chunk+1,chunk+n+1),**result)))
    df=pd.concat(rows,ignore_index=True)
    save(df,R/'runs.csv')
    keys=['source','mode','scenario','variant']
    z=df.groupby(keys)[list(result)].mean()
    z['persistence_rate']=z.persistent/z['repeat']
    z['eligible_fraction']=z.readable/117
    for label in ['repeat','cross','test','combined']:
        z[label+'_sensitivity']=z[label+'_tp']/z.eligible_pos
        z[label+'_fpr']=z[label+'_fp']/z.eligible_neg
    save(z.reset_index(),R/'stress.csv')
    pivot=df.pivot(index=['mode','variant','run'],columns='scenario',values='persistent')
    gap=(pivot.P_product-pivot.M_measurement).rename('paired_gap')
    u=gap.groupby(level=[0,1]).agg(['mean','std','size'])
    u['mcse']=u['std']/np.sqrt(u['size'])
    u['P05']=gap.groupby(level=[0,1]).quantile(.05);u['P95']=gap.groupby(level=[0,1]).quantile(.95)
    u.insert(0,'source','SIMULATED')
    save(u.reset_index(),R/'paired_gaps.csv')
    print(u.round(3).to_string())
    print('weak flags',support['weak'][ci].sum())
def main():
    tr,pool,h,late=load()
    best=evaluate(tr,h,late)
    ref=reference(tr,pool,h)
    experiment(pool,h,ref,best)
    from field import design
    design(pool,ref)
    inputs=[B/'data.npz',B/'model_metadata.json',A/'repeat_event_values_anonymous.csv',A/'source_ranges_anonymous.npz',A/'statistical_candidates_anonymous.csv']
    manifest={'mode':'simulation_only','freeze':'no new ground truth','development_choice':best,'posthoc':'guard','numpy':np.__version__,'pandas':pd.__version__,'inputs':{p.name:sha(p) for p in inputs},'code':{p.name:sha(p) for p in [D/'protocol.json',*D.glob('*.py')]}}
    (R/'run.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
if __name__=='__main__':main()
