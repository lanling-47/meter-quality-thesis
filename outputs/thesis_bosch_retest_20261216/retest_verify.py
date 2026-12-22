import csv,statistics,json,math,re
from collections import defaultdict, Counter
def verify(out,body):
    v=out.parent/'bosch_followup_v2_20261215'
    def read(name):
        with (v/name).open(encoding='utf-8-sig',newline='') as f:
            yield from csv.DictReader(f)
    text=(body/'bosch_retest.tex').read_text(encoding='utf8').replace(' ','')
    proto=(body/'bosch_retest_protocol.tex').read_text(encoding='utf8').replace(' ','').replace(r'\,','')
    res=[]
    def ok(name,details):
        res.append(dict(check=name,passed=True,details=details))
    det=defaultdict(list)
    for r in read('results/forecast_details.csv'):
        det[r['method'],r['stage']].append(r)
    labels=['沿用首检值','合并差值','同型加权差值','局部差值','局部收缩','近邻读数','事后回退']
    for name,label in zip(['unchanged','pooled','type','local','local_shrink','near_level','guard_posthoc'],labels):
        early=det[name,'earlier_forward']
        late=det[name,'late_replay']
        assert len(early)==76 and len(late)==9 and min(int(i['n_train']) for i in early)>=15
        values=[statistics.mean(float(t[c]) for t in data) for data,c in [(early,'energy_mA'),(late,'energy_mA'),(late,'mae1'),(late,'mae2')]]
        wins=sum(float(a['energy_mA'])<float(b['energy_mA']) for a,b in zip(late,det['unchanged','late_replay']))
        expected=label+''.join('&%.4f'%x for x in values)+'&'+(str(wins) if name!='unchanged' else '---')
        assert expected in text,expected
        ok('table 5.7',expected)
    g=[float(r['energy_mA']) for r in det['guard_posthoc','late_replay']]
    n=[float(r['energy_mA']) for r in det['near_level','late_replay']]
    assert [i+1 for i in range(9) if g[i]!=n[i]]==[2,7]
    assert round((sum(g)-g[6])/8,4)==.0528 and round((sum(n)-n[6])/8,4)==.0487
    assert [int(r['outside_local']) for r in read('results/support.csv')] and sum(int(r['outside_local']) for r in read('results/support.csv'))==93
    assert sum(int(r['outside_global']) for r in read('results/support.csv'))==65
    ev=list(read('simulation/02_evaluation_only.csv'))
    assert len(ev)==2149 and sum(r['arm']=='flag' and r['limited_support']=='True' for r in ev)==94
    assert len({(r['unit'],r['scenario']) for r in read('simulation/03_observed_stages.csv')})==8596
    ok('historical influence and four scenarios',{'late_pairs':9,'changed':[2,7],'support_fallback':94,'unique_units':2149})
    groups=defaultdict(dict)
    counts=defaultdict(Counter)
    for r in read('results/runs.csv'):
        assert r['source']=='SIMULATED'
        key=(r['mode'],r['variant'],r['scenario'])
        assert r['run'] not in groups[key]
        groups[key][r['run']]=int(r['persistent'])
        counts[key].update({c:int(r[c]) for c in list(r)[5:]})
    assert len(groups)==48 and all(len(g)==2000 for g in groups.values())
    for r in read('results/paired_gaps.csv'):
        p,m=(groups[r['mode'],r['variant'],k] for k in ['P_product','M_measurement'])
        gap=[p[i]-m[i] for i in p]
        q=statistics.quantiles(gap,n=20,method='inclusive')
        vals=(statistics.mean(gap),q[0],q[-1])
        assert all(abs(a-float(r[b]))<1e-7 for a,b in zip(vals,['mean','P05','P95']))
        ok('paired simulated differences',[r['mode'],r['variant'],*vals])
    for name,label in zip(['default','low_return','selective_loss','weak_test','strong_test'],['默认条件','低回传','选择性缺失','检查较弱','检查较强']):
        data=counts['guard_posthoc',name,'C_mixed']
        row=label+''.join('&%.2f'%(data[f]/2000) for f in ['pair','inspected','readable','action','off_target','tracked'])
        assert row in text,row
        ok('table 5.8',row)
    a=counts['guard_posthoc','default','C_mixed']
    assert [round(a[k]/a[base]*100,1) for k,base in [('test_tp','eligible_pos'),('test_fp','eligible_neg'),('combined_tp','eligible_pos'),('combined_fp','eligible_neg')]]==[82,6,61.2,4.1]
    for sc,expect in [('P_product',[55.75,41.48,92.96]),('M_measurement',[66.26,43.29,81.03])]:
        t=counts['guard_posthoc','selective_loss',sc]
        assert [round(x,2) for x in (t['pair']/2000,t['persistent']/2000,t['persistent']/t['repeat']*100)]==expect
    ok('selection and simulated checks','aggregate same readable subset')
    roster=list(read('field/roster_private.csv'))
    assert len(set(r['device_id'] for r in roster))==len(list(read('field/blank.csv')))==235
    assert sum(r['arm']=='flag' for r in roster)==117
    for p,d in set((r['product'],r['day']) for r in roster):
        rr=[r for r in roster if r['product']==p and r['day']==d]
        control=[r for r in rr if r['arm']=='control']
        expected=f"{p}&8月{d[-2:]}日&{len(rr)-len(control)}&{control[0]['stratum_n']}&{len(control)}&{len(rr)}"
        assert expected in proto,expected
    ok('table A.11','five strata, 117 flagged + 118 controls, no field returns')
    return res
