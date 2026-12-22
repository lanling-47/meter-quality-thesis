"""Separate, blinded, versioned field return. Never combine with simulated outcomes."""
from data import F,R,cfg,sha,save
import numpy as np,pandas as pd,sys,io
from pathlib import Path
base=['source','device_id','day','product']
stages=['复测','换环境','处置后','随访']
fields=['身份已核','同条件已核','首检时间','首检设备','首检程序','首检量程','首检电压_V']
for s in stages:fields += [s+k for k in ['时间','事件号','设备','程序','量程','电压_V','漏电1_mA','漏电2_mA']]
fields+=['换环境变更项','独立检查证据号','检查时间','处置记录号','处置时间','结论','结案时间','结案证据号','核验人代号']
def design(pool,ref):
    rng=np.random.default_rng(cfg['seed']+301)
    rows=[]
    for _,g in pool.groupby(['product','day']):
        for label,d in g.groupby('arm'):
            n=len(d) if label=='flag' else min(len(d),max(1,g.arm.eq('flag').sum()))
            q=d.loc[rng.choice(d.index,n,replace=False)].copy()
            q['stratum_n']=len(d);q['draw_n']=n;q['prob']=n/len(d);q['weight']=len(d)/n
            rows.append(q)
    g=pd.concat(rows).sample(frac=1,random_state=cfg['seed']).reset_index(drop=True)
    g.insert(0,'source','FIELD')
    a=g[base].copy()
    for col in fields:a[col]=''
    F.mkdir(exist_ok=True)
    for name,df in [('roster_private.csv',g),('blank.csv',a),('reference.csv',ref)]:
        path=F/name
        text=df.to_csv(index=False,float_format='%.10g',lineterminator='\n')
        if path.exists():
            if path.read_text(encoding='utf-8-sig')!=text:raise ValueError('现场文件已变化，拒绝覆盖 '+name)
        else:path.write_bytes(text.encode('utf-8-sig'))
    print('field roster',len(g))
def audit(src):
    key=pd.read_csv(F/'roster_private.csv',dtype=str,keep_default_na=False)
    df=pd.read_csv(src,dtype=str,keep_default_na=False)
    if list(df.columns)!=base+fields or not len(df):raise ValueError('请使用本版现场模板')
    df=df.apply(lambda s:s.str.strip())
    if df.device_id.duplicated().any() or not df.source.eq('FIELD').all() or df.apply(lambda s:s.str.contains(r'(?i)^SIM2-|^SIM-|SIMULATED|^模拟|^[=+@]')).any().any():raise ValueError('来源或重复键异常')
    z=key.merge(df,on=base,how='outer',indicator=True,validate='one_to_one').fillna({f:'' for f in fields})
    if z._merge.eq('right_only').any():raise ValueError('设备键或型号日期有误')
    z=z.drop(columns='_merge')
    for c in ['身份已核','同条件已核']:
        if not z[c].isin(['','是','否','待核']).all():raise ValueError(c)
    if not z.结论.isin(['','未决','产品侧故障','测量条件异常','未发现产品故障','其他','多因素']).all():raise ValueError('结论字典')
    for c in fields:
        if c.endswith(('_V','_mA')):
            a=pd.to_numeric(z[c].where(z[c]!=''),errors='raise')
            if not np.isfinite(a.dropna()).all() or (a<0).any() or (c.endswith('_V') and (a==0).any()):raise ValueError(c)
    codes=z[[s+'事件号' for s in stages]].to_numpy().ravel()
    if pd.Series(codes[codes!='']).duplicated().any() or z.loc[z.结案证据号.ne(''),'结案证据号'].duplicated().any():raise ValueError('事件或结案证据号重复')
    def full(cols):return z[cols].ne('').all(axis=1)
    def group(st):return full([c for c in fields if c.startswith(st) and c!='换环境变更项'])
    time=pd.to_datetime(z.day)
    for stage in ['首检','复测','换环境','检查','处置','处置后','随访','结案']:
        c=stage+'时间'
        t=pd.to_datetime(z[c].where(z[c].ne('')),format='%Y-%m-%d %H:%M:%S',errors='raise')
        if (t<time).any() or (stage=='首检' and (t.notna() & t.dt.strftime('%Y-%m-%d').ne(z.day)).any()):raise ValueError('时序冲突 '+c)
        time=t.fillna(time)
    pre=z.身份已核.eq('是')&z.同条件已核.eq('是')&group('首检')&group('复测')
    for suffix in ['设备','程序','量程']:
        pre&=z['首检'+suffix].eq(z['复测'+suffix])
    cross=pre&group('换环境')&z.换环境变更项.ne('')
    end=cross&full(['独立检查证据号','检查时间','结案证据号','结案时间','核验人代号'])&z.结论.isin(['产品侧故障','测量条件异常','未发现产品故障','多因素'])
    end&=z.结论.eq('未发现产品故障')|(full(['处置记录号','处置时间'])&group('处置后'))
    z['进度']=np.select([end,cross,pre,z[fields].ne('').any(axis=1)],['字段齐待人工核实','双次复核已录','复测已录','待补证'],default='未回传')
    refs=pd.read_csv(F/'reference.csv',dtype={'product':str}).set_index('product')
    for stage,ok in [('复测',pre),('换环境',cross)]:
        z[stage+'同向尾部']='未评'
        for i,r in z[ok&z.arm.eq('flag')].iterrows():
            j=r.index_channel;val=float(r[stage+'漏电'+j+'_mA'])
            low=r.direction=='below'
            threshold=refs.loc[r['product'],('low' if low else 'high')+j]
            z.at[i,stage+'同向尾部']='是' if (val<threshold if low else val>threshold) else '否'
    return z
def export(src):
    z=audit(src)
    tag='_'.join(sha(p)[:10] for p in [src,Path(__file__),F/'reference.csv',F/'roster_private.csv'])
    path=F/('review_'+tag+'.csv')
    if not path.exists():save(z,path)
    print(z.进度.value_counts().to_dict(),path.name)
if __name__=='__main__':export(Path(sys.argv[1]) if len(sys.argv)>1 else F/'blank.csv')
