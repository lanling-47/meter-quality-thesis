"""Fixed design for local display features, no choice on replay results."""
from experiment import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
def features(d,k,r=6,c=7):
    m=d.lcd_missing_segments.to_numpy(float)
    extra=d[['lcd_incoming_lot_margin_proxy','placement_offset_sim_mm','aoi_wetting_fraction_sim']].to_numpy(float)
    if k=='count':return m[:,None]
    default=np.c_[m,np.log1p(m),np.maximum(m-6,0),np.maximum(6-m,0),m==6,m==7]
    if k=='shape':return default
    if k=='joint':return np.c_[default,extra]
    if k=='topology':return np.c_[m/(r*c),np.minimum(abs(m-r)/r,abs(m-c)/c),m==r,m==c,extra]
    raise ValueError(k)
def fitheads():
    d=load('train',True)
    d=d[d.confirmed_cause_code.isin(['LCD_CONTACT','LCD_DRIVER'])]
    assert len(d)==232
    return {k:make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000,class_weight='balanced',solver='lbfgs',random_state=17)).fit(features(d,k),d.confirmed_cause_code.eq('LCD_DRIVER')) for k in ('count','shape','joint','topology')}
def rerank(p,d,h,k='joint',r=6,c=7):
    if k=='original':return p.copy()
    q=h[k].predict_proba(features(d,k,r,c))[:,1]
    pp=p.astype(float).copy()
    pp[:,[4,7]]=p[:,[4,7]].astype(float).sum(1,keepdims=True)*np.c_[1-q,q]
    assert np.allclose(pp.sum(1),p.sum(1),atol=1e-6)
    return pp
def frozen(d):
    folder=ROOT/'outputs/meter_display_model_repair_20261214'
    x,o,_,y=v.tensors(d,CFG)
    ps=[]
    for s in v.SEEDS:
        pt=folder/'neural'/f'debias_{s}.pt'
        assert v.digest(pt)==v.read(pt.with_suffix('.json'))['sha256']
        model=net_for('sym_ds')
        model.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True));model.eval()
        with torch.no_grad():ps.append(model(x,o)['probs_fused'].numpy())
    return temperature(np.mean(ps,axis=0),v.read(folder/'replay'/'frozen.json')['temperature']),y.numpy()
def main():
    heads=fitheads()
    rows=[];cases=[]
    for scenario in ['test','standard','alternative_topology']:
        if scenario=='test':d=load('test',True)
        else:
            f=v.RUN/('stress' if scenario=='standard' else 'sensitivity/alternative_topology')
            d=pd.read_csv(f/'replicas.csv')
            d=d[d.eligible_single_cause_label.eq(1)].copy().reset_index(drop=True)
        p,y=frozen(d)
        r,c=(3,14) if scenario=='alternative_topology' else (6,7)
        for k in ['original',*heads,'stale']:
            if k=='stale':new=rerank(p,d,heads,'topology',6,7)
            else:new=rerank(p,d,heads,k,r,c)
            m,_,rank,cm=metrics(new,y)
            if k=='joint' and scenario=='test':
                assert abs(m['nll']-.332278)<.00001 and m['hits']==162
            rows.append(dict(scenario=scenario,features=k,ct=cm[4,4],dr=cm[7,7],ct_n=cm[4].sum(),dr_n=cm[7].sum(),**m))
            cases.append(d[['sample_id','batch_id','confirmed_cause_code']].assign(scenario=scenario,features=k,rank=rank))
    z=pd.concat(cases)
    z.to_csv(HERE/'head_case_ranks.csv',index=False)
    a=z[z.scenario=='standard'].merge(z[z.scenario=='alternative_topology'],on=['sample_id','batch_id','features','confirmed_cause_code'],validate='one_to_one')
    a=a[a.confirmed_cause_code.isin(['LCD_CONTACT','LCD_DRIVER'])]
    b=a.assign(standard=a.rank_x.eq(1),alternate=a.rank_y.eq(1)).groupby(['features','confirmed_cause_code']).agg(n=('rank_x','size'),standard=('standard','sum'),alternate=('alternate','sum'))
    b.to_csv(HERE/'topology_matched.csv')
    pd.DataFrame(rows).to_csv(HERE/'topology.csv',index=False)
    print(pd.DataFrame(rows)[['scenario','features','ct','dr','hits','macro_f1','nll']].to_string(index=False));print(b)
    # Manufacturing variance decomposition in the pre-inspection test population.
    d=load('test')
    result=[]
    for col in CFG['mfg']:
        z=d[col];g=d.groupby('batch_id')[col]
        ss=((z-z.mean())**2).sum()
        result.append([col,g.nunique().gt(1).sum(),((z-g.transform('mean'))**2).sum()/ss if z.nunique()>1 else np.nan])
    t=pd.DataFrame(result,columns=['field','variable_batches','within_fraction'])
    print(t.to_string(index=False));t.to_csv(HERE/'variance.csv',index=False)
if __name__=='__main__':main()