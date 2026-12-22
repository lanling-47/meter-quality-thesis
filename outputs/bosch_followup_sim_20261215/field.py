"""现场记录单独统计，永不以模拟行填补缺失。只检查记录形式，不代替人工签署。"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from generate import F, FIELD, READINGS, save, digest

def audit(src):
    key=pd.read_csv(F/'分析员分组表.csv',dtype=str)
    data=pd.read_csv(src,dtype=str,keep_default_na=False)
    schema=['来源','设备键','日期','型号']+FIELD
    if set(data.columns)!=set(schema) or data.empty:
        raise ValueError('需要现场模板的完整列名，不能导入模拟表')
    data=data[schema].apply(lambda x:x.str.strip())
    if not data.来源.eq('FIELD').all() or data.设备键.duplicated().any():
        raise ValueError('来源或设备键重复错误')
    if data.apply(lambda x:x.str.contains(r'(?i)SIMULATED|SIM-S[0-9]|^模拟|^[=+@]')).any().any():
        raise ValueError('禁止模拟标识及公式')
    z=key.merge(data,on=['设备键','日期','型号'],how='outer',indicator=True,validate='one_to_one')
    if z._merge.eq('right_only').any(): raise ValueError('设备、日期或型号与名册不一致')
    z=z.drop(columns='_merge').fillna('')
    z['来源']='FIELD'
    for c in READINGS+['实际电压_V']:
        a=pd.to_numeric(z[c].where(z[c].ne('')),errors='raise')
        if (~np.isfinite(a.dropna())).any() or (a<0).any() or (c=='实际电压_V' and (a==0).any()):
            raise ValueError('数值或单位待核 '+c)
    for c in ['身份已核','同条件已核']:
        if not z[c].isin(['','是','否','待核']).all(): raise ValueError(c+'请填是、否、待核或留空')
    if not z.工程结论.isin(['','未决','产品侧故障','测量条件异常','未发现产品故障','其他']).all():
        raise ValueError('工程结论不在约定字典')
    t=pd.to_datetime(z.复测时间.where(z.复测时间.ne('')),errors='raise')
    if (t<pd.to_datetime(z.日期)).any(): raise ValueError('复测早于首检日期')
    for c in ['复测事件号','结案证据号']:
        if z.loc[z[c].ne(''),c].duplicated().any(): raise ValueError('逐台记录号码重复 '+c)
    def filled(cols): return z[cols].ne('').all(axis=1)
    pre=z.身份已核.eq('是')&z.同条件已核.eq('是')&filled(['程序版本','量程与模式','实际电压_V','复测时间','复测事件号']+READINGS[:2])
    end=pre&filled(['独立检查依据','结案证据号','核验人代号'])&z.工程结论.isin(['产品侧故障','测量条件异常','未发现产品故障'])
    needs=z.工程结论.isin(['产品侧故障','测量条件异常'])
    end&=~needs|filled(['处置记录']+READINGS[4:])
    z['记录进度']=np.select([end,pre,z[FIELD].ne('').any(axis=1)],['结案字段齐待人工核实','复测字段齐待补证','待补证'],default='未回传')
    z['首检通道同向尾部复现']='未评'
    # 与模拟端同一描述性判据。独立核对完成之前不输出故障判定。
    from generate import OUT,L
    ref=pd.read_csv(OUT/'历史约束.csv').set_index(['型号','通道'])
    for idx,row in z[pre & z.原队列.eq('候选')].iterrows():
        b=ref.loc[(row.型号,row.通道)]
        val=float(row[READINGS[L.index(row.通道)]])
        flag=val<b.P05_mA if row.方向=='below' else val>b.P95_mA
        z.at[idx,'首检通道同向尾部复现']='是' if flag else '否'
    return z

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,nargs='?',default=F/'现场空白模板.csv')
    src=p.parse_args().source
    z=audit(src)
    print(pd.crosstab(z.原队列,z.记录进度).to_string())
    target=F/('现场核查_'+digest(src)[:12]+'.csv')
    if not target.exists(): save(z,target)
    print(target)
