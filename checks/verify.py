from pathlib import Path
import math, csv, hashlib, sys, statistics
from datetime import datetime
from collections import defaultdict, Counter
out=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else out.parent
src=root/'outputs/thesis_v73_20261214/analysis'
mapping=out/'relative_time.csv'
def read(p):
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
rows=[r for r in read(mapping) if r['split']=='test']
times={r['sample_id']:r for r in rows}
assert len(rows)==len(times)==2500
batches=defaultdict(list)
start={};snap={}
for u,r in times.items():
    batches[r['batch_id']].append(u)
    start[u]=datetime.fromisoformat(r['initial_test_at'])
    snap[u]=datetime.fromisoformat(r['snapshot_at'])
assert len(batches)==125
for g in batches.values():
    g.sort(key=snap.get)
    assert len(g)==20 and all((snap[b]-snap[a]).total_seconds()==18 for a,b in zip(g,g[1:]))
assert all((start[u]-snap[u]).total_seconds()==90 for u in times)
print('时间单位秒，整批就绪时已到首检时点的台数',Counter(sum(start[u]<=snap[g[-1]] for u in g) for g in batches.values()))
probs=read(src/'risk_predictions.csv')
summary=[]
bygroup={}
for model in ['debias','logistic']:
    r={x['sample_id']:x for x in probs if x['model']==model}
    assert r.keys()==times.keys() and all(x['batch_id']==times[u]['batch_id'] for u,x in r.items())
    for target in ['any','metering','communication','display']:
        for size in (2500,20,5):
            groups=[list(times)] if size==2500 else [g[i:i+size] for g in batches.values() for i in range(0,20,size)]
            chosen=[];ties=0;leads=[]; late=[]
            for g in groups:
                k=len(g)//5
                ready=max(snap[u] for u in g)
                key=lambda u:float(r[u]['p_'+target])
                order=sorted(g,key=lambda u:(-key(u),u))
                ties+=int(key(order[k])==key(order[k-1]))
                chosen.extend(order[:k])
                leads.extend((start[u]-ready).total_seconds() for u in order[:k])
                if size==5:assert min(start[u] for u in g)>ready
            assert len(set(chosen))==500
            y=lambda u:int(r[u]['y_'+target])
            summary.append([model,target,size,len(chosen),sum(map(y,chosen)),sum(map(y,r)),sum(l<=0 for l in leads),min(leads),ties])
            if size==5:
                bygroup[model,target]=[sum(map(y,chosen[j:j+4])) for j in range(0,500,4)]
            print(*summary[-1],"及时入选中的命中",sum(y(u) for u,dt in zip(chosen,leads) if dt>0))
with (out/'复核时点回放.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['模型','目标','同时排序台数','入选台数','命中','事件总数','入选中已到首检时点','入选中最短提前秒数','临界并列组数'])
    w.writerows(summary)
pred=read(src/'predictions.csv')
for model in ['Hybrid','debias','RandomForest','LightGBM','obs_LightGBM']:
    r=[x for x in pred if x['model']==model and x['split']=='test']
    assert len(r)==len(set(x['sample_id'] for x in r))==189
    cols=[k for k in r[0] if k.startswith('p_')]
    rank=[1+sorted(cols,key=lambda k:-float(x[k])).index('p_'+x['confirmed_cause_code']) for x in r]
    assert all(int(x['rank'])==i for i,x in zip(rank,r))
    loss=[-math.log(float(x['p_'+x['confirmed_cause_code']])) for x in r]
    print(model,rank.count(1),sum(i<=2 for i in rank),sum(rank),statistics.mean(loss))
    if model=='Hybrid':
        for level in (.90,.95,.98):
            v=sorted(1-float(x['p_'+x['confirmed_cause_code']]) for x in pred if x['split']=='validation' and x['model']==model)
            assert len(v)==197
            q=v[math.ceil(198*level)-1]
            sets=[{k for k in cols if 1-float(x[k])<=q}|{max(cols,key=lambda k:float(x[k]))} for x in r]
            misses=Counter(x['confirmed_cause_code'] for x,s in zip(r,sets) if 'p_'+x['confirmed_cause_code'] not in s)
            print(level,1-q,sum(map(len,sets)),len(r)-sum(misses.values()),misses)

import random
rng=random.Random(20261218)
groups=[[rng.randrange(125) for _ in range(125)] for b in range(10000)]
for target in ['any','metering','communication','display']:
    diff=[a-b for a,b in zip(bygroup['debias',target],bygroup['logistic',target])]
    bs=sorted(sum(diff[i] for i in g) for g in groups)
    print(target,'每五选一网络减回归',sum(diff),'95%批次配对区间',bs[249],bs[9749])

