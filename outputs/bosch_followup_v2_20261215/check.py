"""External checks and old-generation reference on nine previously seen later pairs."""
from data import *
from field import audit
from tempfile import TemporaryDirectory
def old_compare(tr,h,l):
    old=json.loads((V1/'settings.json').read_text(encoding='utf8'))
    pairs=[]
    for j,row in enumerate(l.itertuples()):
        x=np.array([row.x1,row.x2]);target=np.array([row.y1,row.y2])
        a=xy(tr[tr['product']==row.product])
        lo,hi=np.quantile(a,old['tail_quantiles'],axis=0)
        core=a[((a>=lo)&(a<=hi)).all(1)]
        local=h[h['product']==row.product]
        g=local if len(local)>=old['min_product_pairs'] else h
        v=(y(g)-xy(g)).round(2)
        e=np.clip(v,*np.quantile(v,old['delta_winsor'],axis=0))-np.median(v,axis=0)
        for name,w in old['tail_scenarios'].items():
            prob=(w if ((x<lo)|(x>hi)).any() else old['background'])[0]
            rng=np.random.default_rng([20261215,j,101])
            def draw():
                n=100000
                return (np.where((rng.random(n)<prob)[:,None],core[rng.integers(len(core),size=n)],x)+e[rng.integers(len(e),size=n)]).round(2).clip(min=0)
            z=draw(); z2=draw()
            val=np.linalg.norm(z-target,axis=1)-.5*np.linalg.norm(z-z2,axis=1)
            pairs.append([name,j,val.mean(),val.std()/np.sqrt(len(val)),*abs(np.median(z,axis=0)-target)])
    df=pd.DataFrame(pairs,columns=['method','case_no','energy_mA','mcse','mae1','mae2'])
    save(df,R/'v1_repeat_comparison.csv')
    new=read(R/'forecast_details.csv')
    new=new[new.stage=='late_replay']
    allscores=pd.concat([df,new])[['method','case_no','energy_mA','mae1','mae2']]
    matrix=allscores.pivot(index='case_no',columns='method',values='energy_mA')
    ref=matrix.unchanged
    s=allscores.groupby('method')[['energy_mA','mae1','mae2']].mean()
    s['wins_vs_unchanged']=(matrix.lt(ref,axis=0)).sum()
    s['without_only_candidate']=matrix.loc[l.arm.eq('control')].mean()
    s['only_candidate']=matrix.loc[l.arm.eq('flag')].mean()
    save(s.reset_index(),R/'historical_comparison.csv')
    print(s.round(5).to_string())
def validate():
    tr,p,h,l=load()
    old_compare(tr,h,l)
    files={f.name[:2]:read(f) for f in S.glob('*.csv')}
    a,b,c,t,s=[files[k] for k in ['01','02','03','04','05']]
    assert all(df.source.eq('SIMULATED').all() and 'device_id' not in df for df in files.values())
    assert len(a)==len(b)==a.unit.nunique()==2149 and len(c)==len(t)==8596 and len(s)==468
    assert p.device_id.is_unique and np.allclose(xy(a),xy(p))
    assert b.arm.eq('flag').sum()==117 and set(c.unit)==set(a.unit)
    f=c.merge(t,validate='1:1')
    assert len(f)==8596 and len(f.drop_duplicates(['unit','scenario']))==8596
    progress={}
    for name in ['product','environment','contact']:
        ok=f[name+'_screen'].isin(['positive','negative'])
        pred=f[name+'_screen'].eq('positive')
        gt=f[name+'_latent'].eq(1)
        assert (f[name+'_action'].eq(0)|pred).all()
        progress[name]=[int((ok & pred & ~gt).sum()),int((ok & ~pred & gt).sum())]
        assert min(progress[name])>0
    assert f.filter(like='_latent').sum(axis=1).gt(1).any()
    assert f.latent_relapse.sum()>0 and set(f.assigned_response.dropna().unique())=={0.,.45,.95}
    for stage in ['retest','cross','post','follow']:
        assert f[stage+'1'].isna().equals(f[stage+'2'].isna())
    assert not (f.follow1.notna()&f.post1.isna()).any()
    assert not (f.post1.notna()&f.filter(like='_action').sum(axis=1).eq(0)).any()
    assert not (f.cross1.notna()&f.retest1.isna()).any()
    a=read(R/'runs.csv')
    assert len(a)==96000 and a.source.eq('SIMULATED').all()
    assert a.persistent.le(a['repeat']).all() and a['repeat'].le(a.pair).all()
    assert a.tracked.le(a.post).all() and a.post.le(a.action).all()
    assert a.eligible_pos.add(a.eligible_neg).eq(a.readable).all()
    assert a.groupby(['mode','variant','scenario']).size().eq(2000).all()
    m=read(F/'roster_private.csv')
    assert m.device_id.nunique()==235 and (m.prob>0).all() and np.isclose(m.weight.sum(),2149)
    assert set(m.loc[m.arm=='flag','device_id'])==set(p.loc[p.arm=='flag','device_id'])
    assert set(zip(m['product'],m.day,m.arm))==set(zip(p['product'],p.day,p.arm))
    assert audit(F/'blank.csv').进度.eq('未回传').all()
    with TemporaryDirectory() as temp:
        tk=Path(temp)/'check.csv'
        def invalid(d):
            save(d,tk)
            try: audit(tk)
            except ValueError:return
            raise AssertionError('accepted invalid')
        invalid(f.head(2))
        u=pd.read_csv(F/'blank.csv',keep_default_na=False,dtype=str).iloc[:1].copy()
        invalid(pd.concat([u,u]));invalid(u.assign(来源='SIMULATED'))
        invalid(u.assign(device_id='SIM2-01234'));invalid(u.assign(复测时间='2000-01-01 00:00:00'))
        invalid(u.assign(复测漏电1_mA='-1'))
        u.loc[:,['身份已核','同条件已核']]='是'
        for i,stage in enumerate(['首检','复测','换环境','检查','处置','处置后','随访','结案']):
            u[stage+'时间']=u.day+' 10:0'+str(i)+':00'
        for col in u:
            if u[col].iat[0]=='':u[col]='1' if col.endswith(('_V','_mA')) else ('test'+col if col.endswith('事件号') else 'test')
        u['结论']='产品侧故障'
        save(u,tk)
        assert audit(tk).进度.eq('字段齐待人工核实').sum()==1
        u['换环境设备']=''
        save(u,tk)
        assert audit(tk).进度.eq('字段齐待人工核实').sum()==0
    for fn,hsh in json.loads((R/'run.json').read_text())['inputs'].items():
        assert sha((B if (B/fn).exists() else A)/fn)==hsh
    print('PASS',progress)
    (R/'checks.json').write_text(json.dumps({'source_files_unchanged':True,'synthetic_only':True,'no_real_closures':True,'stress_rows':len(a),'screen_false_positive_false_negative':progress,'field_template':235,'invalid_inputs_rejected':True},indent=2),encoding='utf8')
if __name__=='__main__':validate()
