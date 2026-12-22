from pathlib import Path
import csv
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'results'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'text.color':'#17314B','axes.labelcolor':'#17314B'})
fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.6))
fig.subplots_adjust(left=.125,right=.95,wspace=.66,top=.76,bottom=.22)
x={r['method']:float(r['energy_mA']) for r in csv.DictReader((D/'historical_comparison.csv').open(encoding='utf-8-sig'))}
g=[x[k] for k in ['unchanged','S2_测量主导','pooled','near_level','guard_posthoc']]
a.barh(range(5),g,color=['#9eafbf','#9eafbf','#9eafbf','#b46636','#197769'],height=.55)
a.set_yticks(range(5),['沿用首检','旧版 S2 / S3','合并差值','早期选型','事后回退方案'])
a.invert_yaxis()
for i,v in enumerate(g):a.text(v+.002,i,f'{v:.4f}',va='center',fontsize=9)
a.set_xlim(0,.145);a.set_xlabel('双路能量评分（mA，低值较好）')
a.set_title('A   历史后测回放 · 9 台',loc='left',pad=14,fontweight='bold')
z={r['variant']:SimpleNamespace(**{k:float(r[k]) for k in ['mean','P05','P95']}) for r in csv.DictReader((D/'paired_gaps.csv').open(encoding='utf-8-sig')) if r['mode']=='guard_posthoc'}
g=[z[k] for k in ['default','equal','low_return','selective_loss','reverse']]
b.axvline(0,color='#75899c',linewidth=.8)
for i,r in enumerate(g):
    b.plot([r.P05,r.P95],[i,i],lw=3,color='#bccbd5')
    b.scatter(r.mean,i,s=48,color='#197769' if r.mean>0 else '#b46636',zorder=4)
    b.text(r.P95+.55,i,f"{r.mean:+.2f}",va='center',fontsize=9)
b.set_yticks(range(5),['默认假设','持续概率相同','回传减少','选择性缺失','持续概率反转'])
b.invert_yaxis();b.set_ylim(4.5,-.5);b.set_xlim(-9,16)
b.set_xlabel('产品主导减测量主导（台 / 每轮 117 台）')
b.set_title('B   模拟持续复现台数差 · 2,000 轮',loc='left',pad=14,fontweight='bold')
fig.text(.035,.91,'博世电锤双路漏电复核   /   历史回放与模拟压力测试',fontsize=15,fontweight='bold')
fig.text(.035,.04,'左图仅涉及一个型号，回退方案在查看后测后提出。右图圆点为配对均值，横线为模拟差值的第 5 至 95 百分位。两图均不反映现场故障检出率。',fontsize=9)
fig.savefig(D/'evidence.png',dpi=185)
