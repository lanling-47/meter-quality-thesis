"""Forward manufacturing simulation. Observations != latent local defects.

All samples use one proposal law. Only T0 outcome quotas select observations.
Repair/diagnostic records are generated AFTER selection, without rejection.
Simulator mechanisms are not enterprise-confirmed causal evidence.
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import itertools
import json
import math
import sys
import numpy as np
import pandas as pd
from source_reader import read_sources, CONDITIONS, FILES, dump, digest

ROOT = Path(__file__).resolve().parent
C = json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
CODES = C['cause_codes']
NAMES = ['CT特性与校准补偿不匹配','采样连接焊点接触异常','PCB高阻节点残留泄漏',
         'RS485连接焊点接触异常','LCD连接接触异常','供电滤波/稳压裕量不足',
         'RS485收发器电气裕量不足','LCD屏体/驱动电气异常']
ACTIONS = ['复核多点CT并重新校准','局部返修采样连接焊点','局部清洗并充分干燥高阻节点',
           '局部返修RS485连接焊点','重新定位LCD连接','更换滤波/稳压组件',
           '更换RS485收发器','更换LCD屏体/驱动组件']
GROUPS = ['计量校准','采样连接焊接','焊后清洁','通信接口焊接','显示连接装配','供电组件装配','通信来料','显示来料']
CHECKS = ['多点CT与补偿残差检查','采样焊点显微及导通检查','局部离子残留与绝缘检查',
          'RS485连接导通检查','SEG/COM连接检查','供电纹波与负载检查',
          '收发器电气特性检查','屏体/驱动电气检查']
LIMITS = np.array(C['error_limits_pct'])
CURRENT = np.repeat([.05,.1,1,6,12],2)
PFANGLE = np.array([0, math.pi/3]*5)
OBS = [f'error_{x}_pct' for x in CONDITIONS]+['comm_failures','lcd_missing_segments']
SOURCE = None


def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def csv(name, rows, root=ROOT):
    df = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(root/name,index=False,encoding='utf-8-sig')
    return df
def json_safe(v):
    if isinstance(v,dict): return {str(k):json_safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [json_safe(x) for x in v]
    if isinstance(v,np.ndarray): return json_safe(v.tolist())
    if isinstance(v,np.generic): return json_safe(v.item())
    if isinstance(v,float) and not math.isfinite(v): return None
    return v


def init_sources():
    global SOURCE
    SOURCE = read_sources(ROOT/'sources')
    return SOURCE


def batch_recipe(rng, bid, split, source_meter, source_ct, source_crystal):
    _,_,_,ac,_,zref,_,_,_ = SOURCE
    q = rng.normal(0,.55)
    zdelta = rng.normal(0,4) - rng.binomial(1,.10)*rng.uniform(6,18)
    zactual = zref + rng.normal(0,1,10)
    zactual[7:] += zdelta
    speed = 100+rng.normal(0,4)+.25*(-zdelta)
    residue = rng.lognormal(-1.95+.25*q,.40)
    paste = rng.normal(.15*q,.55)
    offset = rng.normal(0,.012)
    curves = ac[source_ct,:,:3,:].copy()
    curves[:,:,0] += rng.normal(0,.10) + rng.normal(0,.035,(2,3))
    curves[:,:,1] += rng.normal(0,1.0) + rng.normal(0,.4,(2,3))
    # Records shared at batch granularity, not a perfect test of every joint/node.
    readz = zactual+rng.normal(0,1.5,10)
    ionic = round(max(0,residue+rng.normal(0,.045)),3)
    aoi = float(np.clip(.94+.002*zdelta-.04*paste+rng.normal(0,.045),.45,1))
    return dict(batch_id=bid,split=split,source_meter=source_meter,source_ct=source_ct,
        source_crystal=source_crystal,q=q,zactual=zactual,readz=readz,speed=speed,
        residue=residue,paste=paste,offset=offset,curves=curves,ionic=ionic,aoi=aoi,
        power_lot_margin=float(rng.normal(.78,.12)),rs_lot_margin=float(rng.normal(.78,.10)),
        lcd_lot_margin=float(rng.normal(.80,.10)),cal_bias=float(rng.normal(0,.035)))


def propose(rng,b, measurement_multiplier=1.0):
    """No label, cause code, or desired repair result enters this function."""
    _,background,_,ac,_,zref,_,_,_=SOURCE
    # Every unit has all mechanisms. Rare excursions are independent with a
    # shared batch quality factor; simultaneous risks are explicitly possible.
    risk = rng.random(8)<sigmoid(-3.35+.40*b['q'])
    ct = b['curves'].copy()
    ct[:,:,0] += rng.normal(0,.07)+rng.normal(0,.025,(2,3))
    ct[:,:,1] += rng.normal(0,1.0)+rng.normal(0,.3,(2,3))
    ct[:,:,0] += risk[0]*rng.choice([-1,1])*rng.uniform(.35,1.7)
    ct[:,:,1] += risk[0]*rng.choice([-1,1])*rng.uniform(2,12)
    measured_ct = b['curves'].copy()+rng.normal(0,[.035,.45],(2,3,2))
    gain = -(measured_ct[0,2,0]-ac[b['source_ct'],0,2,0])+b['cal_bias']+rng.normal(0,.035)
    phase = -(measured_ct[0,2,1]-ac[b['source_ct'],0,2,1])+rng.normal(0,.7)
    gain += risk[0]*rng.normal(0,.18)
    local_temp = float(b['zactual'][7:].mean()+rng.normal(0,5))
    thermal_risk = float((zref[7:].mean()-local_temp)/12+(b['speed']-100)/22)
    oxidation = rng.lognormal(-.2,.65)
    wet_prob = sigmoid(-3.15+.65*thermal_risk+.7*b['paste']+.6*oxidation)
    weak_joint = rng.random()<wet_prob or risk[1]
    solder = rng.lognormal(-.25,.55) if weak_joint else rng.lognormal(-4.1,.4)
    # Location factor and node susceptibility are unobserved. Board ionic
    # extraction is a noisy proxy, not the true high-impedance node residue.
    local_residue = b['residue']*rng.lognormal(0,.75)+risk[2]*rng.uniform(.18,.85)
    node_suscept = rng.lognormal(-.05,.55)
    leakage = max(0,local_residue-.16)*node_suscept
    rs_joint = (rng.lognormal(-.25,.5) if (rng.random()<sigmoid(-4+.45*thermal_risk+.6*b['paste']) or risk[3]) else rng.lognormal(-4,.45))
    local_offset = b['offset']+rng.normal(0,.018)
    lcd_contact = (rng.lognormal(-.2,.5) if (rng.random()<sigmoid(-4+8*abs(local_offset)) or risk[4]) else rng.lognormal(-4,.45))
    power_margin=b['power_lot_margin']+rng.normal(0,.13)
    power = max(0,.52-power_margin)*1.8+risk[5]*rng.lognormal(-.25,.5)
    rs_device=max(0,.50-b['rs_lot_margin']-rng.normal(0,.13))*1.8+risk[6]*rng.lognormal(-.25,.45)
    lcd_driver=max(0,.50-b['lcd_lot_margin']-rng.normal(0,.12))*1.8+risk[7]*rng.lognormal(-.2,.45)
    direction = int(rng.integers(2))
    ratio=np.interp(CURRENT,[.05,.2,1],ct[direction,:,0])-ac[b['source_ct'],0,2,0]+gain
    ph=np.interp(CURRENT,[.05,.2,1],ct[direction,:,1])-ac[b['source_ct'],0,2,1]+phase
    base=background[b['source_meter']][0]+rng.normal(0,.025)+rng.normal(0,.015,10)
    defect=np.array([1.,solder,leakage,rs_joint,lcd_contact,power,rs_device,lcd_driver])
    actual=dict(ratio=ratio,phase=ph,base=base,defect=defect,
        solder_curve=(.40+.60*(CURRENT/12)**rng.uniform(.12,.55))*(1+rng.uniform(-.12,.20)*np.tile([0,1],5)),
        leakage_curve=rng.uniform(.08,.30)+(1-rng.uniform(.08,.30))*(.05/CURRENT)**rng.uniform(.30,.85),
        leak_sign=int(rng.choice([-1,1])),solder_scale=float(rng.uniform(.75,1.65)),
        power_sign=int(rng.choice([-1,1])),measurement_multiplier=measurement_multiplier,
        intermittency=rng.uniform(.15,.75,8),seg_targets=[rng.choice(42,int(rng.integers(1,6)),replace=False) for _ in range(3)])
    f={f'reflow_zone_{i+1:02d}_reading_sim_C':round(float(v),1) for i,v in enumerate(b['readz'])}
    f.update(conveyor_reading_sim_cm_min=round(float(b['speed']+rng.normal(0,1.5)),1),
        placement_offset_sim_mm=round(float(b['offset']+rng.normal(0,.008)),3))
    for d,dn in enumerate(['up','down']):
        for j,jname in enumerate(['005','020','100']):
            f[f'ct_{dn}_{jname}_ratio_sim_pct']=round(float(measured_ct[d,j,0]),4)
            f[f'ct_{dn}_{jname}_phase_sim_arcmin']=round(float(measured_ct[d,j,1]),2)
    f.update(gain_compensation_increment_sim_pct=round(float(gain),4),
        phase_compensation_increment_sim_arcmin=round(float(phase),2),
        reference_ct_ratio_pct=float(ac[b['source_ct'],0,2,0]),
        reference_ct_phase_arcmin=float(ac[b['source_ct'],0,2,1]),
        cleaning_ionic_measurement_sim_ug_cm2=b['ionic'],aoi_wetting_fraction_sim=round(b['aoi'],3),
        solder_paste_lot_activity_proxy=round(float(np.clip(.80-.08*b['paste']+rng.normal(0,.06),0,1)),3),
        power_incoming_lot_margin_proxy=round(float(np.clip(b['power_lot_margin']+rng.normal(0,.07),0,1)),3),
        rs485_incoming_lot_margin_proxy=round(float(np.clip(b['rs_lot_margin']+rng.normal(0,.07),0,1)),3),
        lcd_incoming_lot_margin_proxy=round(float(np.clip(b['lcd_lot_margin']+rng.normal(0,.07),0,1)),3))
    latent=dict(local_joint_temperature_C=local_temp,local_ionic_proxy=local_residue,node_susceptibility=node_suscept,
        joint_weak=int(weak_joint),thermal_risk=thermal_risk,local_offset_mm=local_offset,
        **{f'latent_{code}':float(v) for code,v in zip(CODES,defect)},
        **{f'excursion_{code}':int(v) for code,v in zip(CODES,risk)})
    return actual,f,latent


def make_round(rng,mult=1.):
    return dict(error=rng.normal(0,.025*mult,10),activation=rng.uniform(0,1,8),
                comm=rng.uniform(0,1,C['comm_trials']),seg=rng.uniform(0,1,42),common=rng.normal(0,.012*mult))


def evaluate(a, rd, factors=None):
    fac=np.ones(8) if factors is None else np.asarray(factors)
    d=a['defect']*fac
    # Intermittent contact response persists across a round but may vary between
    # rounds. CT mismatch is stable; local joint/residue/supply shapes vary by unit.
    act=.35+.65*(rd['activation']<a['intermittency'])
    rr=a['ratio']*fac[0]
    pp=a['phase']*fac[0]*math.pi/(180*60)
    ct=100*((1+rr/100)*np.cos(PFANGLE+pp)/np.cos(PFANGLE)-1)
    sol=-a['solder_scale']*d[1]*a['solder_curve']*act[1]
    leak=a['leak_sign']*2.1*d[2]*a['leakage_curve']
    power=a['power_sign']*.65*d[5]*(.60+.4*np.tile([0,1],5))*act[5]
    err=np.round(a['base']+ct+sol+leak+power+rd['error']+rd['common'],6)
    p=float(np.clip(.001+.20*(1-np.exp(-d[3]*act[3]))+.16*(1-np.exp(-d[6]*act[6]))+.11*(1-np.exp(-d[5]*act[5])),0,.85))
    comm=int((rd['comm']<p).sum())
    probs=np.zeros(42)
    for j,k in enumerate([4,7,5]):
        probability=float(np.clip((d[k]-.25)*.9*act[k],0,.98))
        for segment in a['seg_targets'][j]: probs[segment]=1-(1-probs[segment])*(1-probability)
    missing=np.flatnonzero(rd['seg']<probs).tolist()
    mf=int((abs(err)>LIMITS).any());cf=int(comm>10);lf=int(bool(missing))
    obs=np.r_[err,comm,len(missing)]
    burden=float(np.max(abs(err)/LIMITS)+comm/10+len(missing))
    return dict(error=err,comm_failures=comm,comm_success_rate=1-comm/C['comm_trials'],
        missing=missing,metering_fail=mf,communication_fail=cf,display_fail=lf,
        any_fail=int(mf or cf or lf),obs=obs,burden=burden,
        effects=np.array([ct,sol,leak,power]),comm_probability=p)


def record(uid,bid,result,tid,order,stage,role,attempt=0):
    return dict(test_id=tid,sample_id=uid,batch_id=bid,event_order=order,test_stage=stage,
        record_role=role,repair_attempt=attempt,measurement_temp_C=23,measurement_RH_pct=50,
        measurement_voltage_Un=1,**{f'error_{co}_pct':float(result['error'][j]) for j,co in enumerate(CONDITIONS)},
        comm_trials=C['comm_trials'],comm_failures=result['comm_failures'],comm_success_rate=result['comm_success_rate'],
        lcd_expected_segments=42,lcd_missing_segments=len(result['missing']),
        lcd_missing_positions=';'.join(f'D{s//7+1}-{chr(97+s%7)}' for s in result['missing']),
        **{k:result[k] for k in ['metering_fail','communication_fail','display_fail','any_fail']},
        enterprise_measured=0)


def candidate_mask(t):
    mask=np.zeros(8,bool)
    if t['metering_fail']: mask[[0,1,2,5]]=True
    if t['communication_fail']: mask[[3,5,6]]=True
    if t['display_fail']: mask[[4,5,7]]=True
    return mask


def mechanism_strength(a,k):
    if k==0:
        pp=a['phase']*math.pi/(180*60)
        return float(np.max(abs(100*((1+a['ratio']/100)*np.cos(PFANGLE+pp)/np.cos(PFANGLE)-1))))
    return float(a['defect'][k])


def intervention_truth(a,rd,first):
    # Paired perfect interventions, audit ONLY. No acceptance or confirmation
    # decision uses these results. Minimal sufficient sets reveal joint cases.
    counter=[]; necessary=[]; effects=[]
    for k in range(8):
        fac=np.ones(8);fac[k]=0
        after=evaluate(a,rd,fac)
        counter.append(after)
        if first['any_fail'] and not after['any_fail']: necessary.append(CODES[k])
        effects.append(first['burden']-after['burden'])
    minimal=[]
    if first['any_fail']:
        for size in range(1,4):
            for subset in itertools.combinations(range(8),size):
                if any(set(existing).issubset(subset) for existing in minimal): continue
                fac=np.ones(8);fac[list(subset)]=0
                if not evaluate(a,rd,fac)['any_fail']: minimal.append(subset)
    typ='NORMAL'
    if first['any_fail']:
        typ='SINGLE_SUFFICIENT' if len(necessary)==1 else 'ALTERNATIVE_SUFFICIENT' if len(necessary)>1 else 'JOINT_REQUIRED' if minimal else 'UNRESOLVED_BASELINE_OR_HIGH_ORDER'
    return counter,dict(oracle_single_sufficient_codes=';'.join(necessary),
        oracle_minimal_sets='|'.join('+'.join(CODES[k] for k in sub) for sub in minimal),
        oracle_case_type=typ,**{f'oracle_burden_reduction_{code}':float(v) for code,v in zip(CODES,effects)})


def run(root=ROOT, measurement_multiplier=1., full=True):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(C['seed']);srng=np.random.default_rng(C['split_seed'])
    _,_,refs,_,crystals,zref,raw,meta,manifest=SOURCE
    split_sources=json.loads((ROOT/'source_split_reference.json').read_text(encoding='utf-8'))
    pools={s:sorted([x for x,v in split_sources.items() if v==s],key=int) for s in C['batch_counts']}
    component_pools={'train':list(range(6)),'validation':[6,7],'test':[8,9]}
    split_batches=[s for s,n in C['batch_counts'].items() for _ in range(n)];srng.shuffle(split_batches)
    targets={s:srng.permutation([1]*C['fault_counts'][s]+[0]*(n*C['units_per_batch']-C['fault_counts'][s])) for s,n in C['batch_counts'].items()}
    cursors=Counter();batch_cursors=Counter();rejection=Counter()
    units=[];inputs=[];tests=[];traces=[];batches=[];latent=[];audit=[];truth=[]
    confirmations=[];repairs=[];retests=[];diagnostics=[];decomp=[];logs=[];challenge=[]
    for bi,sp in enumerate(split_batches):
        j=batch_cursors[sp];batch_cursors[sp]+=1
        bid=f'SIM6-B{bi+1:03d}'
        b=batch_recipe(rng,bid,sp,pools[sp][j%len(pools[sp])],component_pools[sp][j%len(component_pools[sp])],component_pools[sp][(j+1)%len(component_pools[sp])])
        batches.append(dict(batch_id=bid,split=sp,recipe_id=f'{bid}-R',recipe_version='SIM-v6',
            **{f'reflow_zone_{k+1:02d}_set_C':float(v) for k,v in enumerate(zref)},
            board_ionic_proxy=b['ionic'],board_aoi_proxy=round(b['aoi'],3),
            process_source=f'{FILES["process"]}|确认版!A55:A64',
            record_grain='炉温及清洁度/AOI为虚拟批次或板级抽检代理，非逐焊点实测'))
        for _ in range(C['units_per_batch']):
            target=int(targets[sp][cursors[sp]]);cursors[sp]+=1
            uid=f'SIM6-U{len(units)+1:05d}'
            for attempt in range(1,10001):
                a,f,l=propose(rng,b,measurement_multiplier);rd=make_round(rng,measurement_multiplier)
                first=evaluate(a,rd)
                if first['any_fail']==target: break
                rejection['t0_outcome_quota']+=1
            else: raise RuntimeError('Outcome stratum not reached')
            # Separate per-unit post-selection stream: repair randomness never
            # changes the distribution or acceptance of subsequent proposals.
            erng=np.random.default_rng(np.random.SeedSequence([C['seed'],len(units)+1,88]))
            inputs.append(dict(sample_id=uid,**f))
            units.append(dict(sample_id=uid,batch_id=bid,split=sp,route='出厂检测',
                sample_label='负样本' if target else '正样本',y_any_fail=target,
                initial_test_id=f'{uid}-T0',provenance='半合成-v6，局部状态与确认记录均为模拟'))
            tests.append(record(uid,bid,first,f'{uid}-T0',100,'首次出厂检测','prediction_target'))
            traces.append(dict(sample_id=uid,batch_id=bid,split=sp,source_background_meter=b['source_meter'],
                ct_source_sample=b['source_ct']+1,crystal_source_sample=b['source_crystal']+1,
                background_source_cells=';'.join(refs[0][b['source_meter']]),ct_sim_lot=f'{bid}-CT',
                crystal_sim_lot=f'{bid}-XT',crystal_reference_ppm=float(crystals[b['source_crystal']]),
                ct_model=meta['ct_model'],crystal_model=meta['crystal_model'],
                source_status='背景来源及虚拟装配，不是真实整机配对'))
            logs.append(dict(sample_id=uid,requested_t0_stratum=target,proposals=attempt,
                repair_based_rejection_count=0,truth_only=1))
            if not full: continue
            latent.append(dict(sample_id=uid,**l,truth_only=1))
            counter,oracle=intervention_truth(a,rd,first)
            truth.append(dict(sample_id=uid,**oracle,truth_only=1))
            for k,after in enumerate(counter):
                audit.append(dict(sample_id=uid,cause_code=CODES[k],intervention='perfect_remove_one_mechanism',
                    t0_fail=target,paired_after_fail=after['any_fail'],before_burden=first['burden'],
                    after_burden=after['burden'],truth_only=1))
            for k,cond in enumerate(CONDITIONS):
                decomp.append(dict(sample_id=uid,condition=cond,background_pct=float(a['base'][k]),
                    ct_effect_pct=float(first['effects'][0,k]),solder_effect_pct=float(first['effects'][1,k]),
                    residue_effect_pct=float(first['effects'][2,k]),supply_effect_pct=float(first['effects'][3,k]),
                    noise_pct=float(rd['error'][k]+rd['common']),final_error_pct=float(first['error'][k]),truth_only=1))
            # Same unit, extra measurement uncertainty challenge; not extra units.
            challenged=dict(rd,error=rd['error']*2,common=rd['common']*2)
            ch=evaluate(a,challenged)
            challenge.append(dict(sample_id=uid,t0_original=target,double_noise_t0=ch['any_fail'],
                **{f'double_noise_{co}':float(ch['error'][k]) for k,co in enumerate(CONDITIONS)},truth_only=1))
            if not target: continue
            pre=[evaluate(a,make_round(erng)) for _ in range(2)]
            for k,v in enumerate(pre):retests.append(record(uid,bid,v,f'{uid}-PRE{k+1}',101+k,'维修前复测','post_t0_evidence'))
            mask=candidate_mask(first)
            checkpos=[]
            for k in range(8):
                # Independent imperfect local check. Conditional on real local
                # state, not on the oracle primary label or a repair outcome.
                detect=C['diagnostic_detect_probability'] if mechanism_strength(a,k)>(.65 if k==0 else .32) else C['diagnostic_false_positive_probability']
                pos=bool(erng.random()<detect)
                checkpos.append(pos)
                diagnostics.append(dict(diagnostic_id=f'{uid}-D{k+1}',sample_id=uid,event_order=110,
                    check_target=CODES[k],check_method=CHECKS[k],positive=int(pos),
                    coverage='local_sample',result='局部检查发现异常证据' if pos else '本次检查未发现明确异常',
                    evidence_origin='imperfect_synthetic_check',enterprise_confirmed=0))
            # Repair priority depends ONLY on observed checks, domain and noisy
            # observable process scores; no access to intervention oracle.
            score=np.array([.2,.2,.2,.2,.2,.2,.2,.2])+2*np.array(checkpos)+1.3*mask+erng.uniform(0,.30,8)
            score[0]+=.25*abs(f['gain_compensation_increment_sim_pct'])
            score[1]+=.35*(1-f['aoi_wetting_fraction_sim'])
            score[2]+=.4*f['cleaning_ionic_measurement_sim_ug_cm2']
            order=np.argsort(-score)
            fac=np.ones(8);performed=[];allpost=[];before_rounds=pre
            for repair_attempt,k in enumerate(order[:C['repair_attempts_max']],1):
                before_fac=fac.copy();eff=float(erng.uniform(*C['repair_efficacy_range']))
                if erng.random()<C['repair_ineffective_probability']: eff=float(erng.uniform(*C['repair_ineffective_efficacy_range']))
                fac[k]*=(1-eff)
                # Local solder rework can also clean nearby residue. Explicitly
                # record co-intervention; such a recovery cannot confirm solder alone.
                co=-1
                if k==1 and erng.random()<.25: co=2;fac[2]*=erng.uniform(.70,.95)
                after=[evaluate(a,make_round(erng),fac) for _ in range(3)]
                pre_burden=float(np.mean([v['burden'] for v in before_rounds]))
                post_burden=float(np.mean([v['burden'] for v in after]))
                failcount=sum(v['any_fail'] for v in after)
                outcome='恢复' if failcount==0 else '部分改善' if post_burden<.8*pre_burden else '未明显改善'
                rid=f'{uid}-R{repair_attempt}'
                repairs.append(dict(repair_id=rid,sample_id=uid,event_order=120+20*(repair_attempt-1),
                    attempt=repair_attempt,repair_target=CODES[k],repair_action=ACTIONS[k],responsible_stage=GROUPS[k],
                    co_intervention_target=CODES[co] if co>=0 else None,
                    unrelated_mechanisms_changed=int(co>=0),outcome=outcome,post_fail_count=failcount,
                    pre_mean_burden=pre_burden,post_mean_burden=post_burden,
                    enterprise_confirmed=0,record_origin='模拟实际维修效能，非理想完全消除'))
                for r,v in enumerate(after):retests.append(record(uid,bid,v,f'{uid}-R{repair_attempt}-POST{r+1}',
                    121+20*(repair_attempt-1)+r,'维修后复测','confirmation_evidence',repair_attempt))
                performed.append(dict(k=int(k),positive=checkpos[k],co=co,outcome=outcome,failcount=failcount))
                allpost.append(after);before_rounds=after
                if failcount==0: break
            stable=all(all(not first[d] or p[d] for d in ['metering_fail','communication_fail','display_fail']) for p in pre)
            supported=[x['k'] for x in performed if x['positive'] and x['outcome'] in ['恢复','部分改善']]
            if len(performed)==1 and performed[0]['failcount']==0 and performed[0]['positive'] and performed[0]['co']<0 and stable:
                status='单因证据支持';confirmed=CODES[performed[0]['k']];label_eligible=1
            elif len(performed)>1 and performed[-1]['failcount']==0 and len(supported)>1 and stable:
                status='多因素证据支持';confirmed=';'.join(CODES[k] for k in supported);label_eligible=0
            elif any(x['outcome'] in ['恢复','部分改善'] for x in performed):
                status='改善待确认';confirmed=None;label_eligible=0
            else: status='未确认';confirmed=None;label_eligible=0
            confirmations.append(dict(confirmation_id=f'{uid}-CONF',sample_id=uid,batch_id=bid,split=sp,
                confirmation_status=status,confirmed_cause_code=confirmed,eligible_single_cause_label=label_eligible,
                pre_retest_fail_count=sum(x['any_fail'] for x in pre),stable_original_domains=int(stable),
                repair_attempts=len(performed),final_post_fail_count=performed[-1]['failcount'],
                evidence_scope='仿真检查/维修证据支持，不等于真实企业确认或微观唯一因果',enterprise_confirmed=0))
        if (bi+1)%50==0: print(f'Generated {len(units)}/{C["total"]}',flush=True)
    udf=csv('样本主表.csv',units,root);fdf=csv('model_inputs.csv',inputs,root);tdf=csv('出厂检测.csv',tests,root)
    csv('来源映射.csv',traces,root);csv('批次配方.csv',batches,root);csv('sampling_log_仅审计.csv',logs,root)
    y=tdf[['sample_id','metering_fail','communication_fail','display_fail']].rename(columns={k:'y_'+k for k in ['metering_fail','communication_fail','display_fail']})
    training=udf[['sample_id','batch_id','split','sample_label','y_any_fail']].merge(fdf,on='sample_id',validate='one_to_one').merge(y,on='sample_id',validate='one_to_one')
    csv('training_dataset_10000.csv',training,root)
    summary=dict(total=len(udf),normal=int((udf.y_any_fail==0).sum()),fault=int(udf.y_any_fail.sum()),
        source_meters=29,source_ct=10,enterprise_confirmed=0,accelerated_meters=0,
        primary_features=len(inputs[0])-1,proposals=sum(x['proposals'] for x in logs),rejections=dict(rejection),
        split_counts=training.groupby('split').y_any_fail.agg(['size','sum']).reset_index().to_dict('records'))
    if full:
        for name,rows in [('故障确认.csv',confirmations),('维修记录.csv',repairs),('复测记录.csv',retests),('诊断检查.csv',diagnostics),
            ('潜在状态_仅审计.csv',latent),('机制处理对照_仅审计.csv',audit),('根因真值_仅审计.csv',truth),
            ('计量数值分解_仅审计.csv',decomp),('测量噪声挑战_仅审计.csv',challenge),('元件抽检来源.csv',raw)]:csv(name,rows,root)
        conf=pd.DataFrame(confirmations)
        diag=training[training.y_any_fail==1].merge(tdf[['sample_id']+OBS],on='sample_id').merge(conf,on=['sample_id','batch_id','split'])
        csv('diagnosis_dataset_1000.csv',diag,root)
        csv('diagnosis_confirmed_single.csv',diag[diag.eligible_single_cause_label==1],root)
        summary.update(confirmation_counts=dict(Counter(conf.confirmation_status)),
            confirmed_single_causes=dict(Counter(conf.loc[conf.eligible_single_cause_label==1,'confirmed_cause_code'])),
            oracle_case_counts=dict(Counter(x['oracle_case_type'] for x in truth if x['oracle_case_type']!='NORMAL')),
            repair_outcomes=dict(Counter(x['outcome'] for x in repairs)),repairs=len(repairs),retests=len(retests),
            fault_domains={k:int(tdf[k].sum()) for k in ['metering_fail','communication_fail','display_fail']})
        delivery=training.merge(tdf.drop(columns=['batch_id','any_fail']),on='sample_id').merge(
            conf[['sample_id','confirmation_status','confirmed_cause_code','eligible_single_cause_label']],on='sample_id',how='left')
        delivery.confirmation_status=delivery.confirmation_status.fillna('不适用：首次通过')
        csv('生产与出厂总表_10000.csv',delivery,root)
        features=list(inputs[0])[1:]
        contract=dict(version=C['version'],primary_features=features,diagnosis_observations=OBS,
            prediction_targets=['y_any_fail','y_metering_fail','y_communication_fail','y_display_fail'],
            diagnosis_target='confirmed_cause_code',diagnosis_filter='eligible_single_cause_label == 1',
            prediction_time='T0之前',diagnosis_time='T0之后，局部诊断检查之前',
            auxiliary_training_only=['已记录维修响应，不是理想反事实'],
            forbidden_inputs=['标识','来源映射','标签','确认状态','诊断检查','复测记录','维修记录','sampling_log','任何仅审计文件'],
            allowed_tables=['model_inputs.csv','出厂检测.csv中的12个首次观测（仅原因分析）'],
            label_policy='初始故障标签不因维修改变；未知/多因不强塞单因类别；单因标签仍为有误差的仿真证据标签',
            simulation_truth_policy='真值独立于证据标签，只可研究审计，禁止作为实用训练/推理特征',
            no_timekeeping_outputs=True,no_accelerated_aging=True,enterprise_confirmed_records=0)
        dump(root/'model_contract.json',contract)
        for m in manifest:
            if m['key']=='aging':m['used_sheets']=['基本误差!C2:AF12，仅初始基线']
        dump(root/'source_manifest.json',manifest);dump(root/'原始规格与配方.json',meta)
        dictionary=[]
        for name in ['model_inputs.csv','出厂检测.csv','故障确认.csv','维修记录.csv','复测记录.csv','诊断检查.csv']:
            frame=pd.read_csv(root/name,encoding='utf-8-sig')
            for field in frame:
                role='检测前输入' if field in features else '首次观测，仅原因分析' if name=='出厂检测.csv' and field in OBS else '标识/检测后证据/标签，不是模型输入'
                if field.endswith('_C'):unit='℃'
                elif field.endswith('_pct'):unit='百分点（数值1表示1%）'
                elif field.endswith('_arcmin'):unit='角分'
                elif field.endswith('_ug_cm2'):unit='μg NaCl当量/cm²'
                elif field.endswith('_mm'):unit='mm'
                elif field.endswith('_cm_min'):unit='cm/min'
                elif field in ['comm_success_rate','aoi_wetting_fraction_sim'] or field.endswith('_proxy'):unit='0~1比例或无量纲代理（见说明）'
                else:unit='计数/编码/文本'
                dictionary.append(dict(table=name,field=field,unit=unit,role=role,provenance='真实背景衍生或未标定仿真假设'))
        csv('数据字典.csv',dictionary,root)
        payload=dict(summary=summary,delivery=json.loads(delivery.to_json(orient='records',force_ascii=False)),
            confirmations=confirmations,repairs=repairs,retests=retests,diagnostics=diagnostics,
            recipes=batches,source_records=raw,dictionary=dictionary)
        dump(root/'workbook_payload.json',json_safe(payload))
    dump(root/'summary.json',json_safe(summary))
    dump(root/'data_hashes.json',{p.name:digest(p) for p in sorted(root.glob('*.csv'))})
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap=argparse.ArgumentParser();ap.add_argument('--sensitivity',action='store_true');args=ap.parse_args()
    init_sources()
    frozen=dict(protocol_sha256=digest(ROOT/'protocol.json'),generator_sha256=digest(Path(__file__)),
        seed=C['seed'],selection='T0 outcome only',performance_target=None)
    dump(ROOT/'generation_frozen.json',frozen)
    if args.sensitivity:run(ROOT/'sensitivity_measurement_x2',2.,False)
    else:run()
