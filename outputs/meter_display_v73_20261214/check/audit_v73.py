"""Read-only v7.3 cross-version audit. No model outputs are used.
Feedback, domain and initial evidence checks adapted from the v7.2 auditor."""
import argparse
import ast
import re
import sys
sys.dont_write_bytecode=True
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEST = Path(__file__).resolve().parent
OUT = DEST.parents[1]
SRC = OUT.parent / 'meter-quality-system' / 'experiments' / 'meter_generator_reflow_v73'
DEFAULT_NEW = OUT / 'meter_samples_reflow_v73_20261214'
DEFAULT_PREVIOUS = OUT / 'meter_samples_reflow_v72_20261214'


def require(test, name):
    if not test:
        raise ValueError(name)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def check_feedback(root, protocol, d, mapping, x, meta):
    """Recompute as-of matches and regressions from source windows without generator imports."""
    path = root / 'feedback/feedback_windows.jsonl'
    require(digest(path) == meta['windows_sha256'], 'window source hash')
    windows = {s: [] for s in protocol['virtual_batches']}
    observed = set()
    with path.open(encoding='utf8') as stream:
        for line in stream:
            block = json.loads(line)
            require(meta['split_by_date'][block['date']] == block['split'], 'feedback split')
            windows[block['split']].append(block)
            for row in block['rows']:
                require(row['source_row'] not in observed and row['timestamp'][:10] == block['date'], 'source row repeated or date differs')
                observed.add(row['source_row'])
    rng = np.random.default_rng(protocol['seed'])
    selected = []
    for split, n in protocol['virtual_batches'].items():
        selected.extend(windows[split][i] for i in sorted(rng.choice(len(windows[split]), n, replace=False)))
    p = protocol['virtual_transport']
    speed = p['speed_cm_min'] / 6.
    positions = np.asarray(protocol['layout']['point_positions_from_left_mm'])
    units = protocol['units_per_virtual_batch']
    lag_min, lag_max = 1e5, -1
    features = d[x[:12]].to_numpy()
    recalculated = np.zeros_like(features)
    lm = p['logging_delay_seconds']
    samples = list(mapping.itertuples(index=False))
    for bi, block in enumerate(selected):
        rows = block['rows']
        origin = datetime.fromisoformat(rows[0]['timestamp'])
        offsets = np.array([(datetime.fromisoformat(r['timestamp']) - origin).total_seconds() for r in rows])
        values = np.array([r['values'] for r in rows])
        require(np.isfinite(values).all() and len(rows) == protocol['window_length'], 'window contents')
        lo, hi = protocol['interval_seconds']
        require(np.all((np.diff(offsets) >= lo) & (np.diff(offsets) <= hi)), 'window gap')
        pref = ';'.join(str(r['source_row']) for i, r in enumerate(rows) if offsets[i]+lm <= p['entry_offset_seconds'])
        for j in range(units):
            ix = bi*units+j
            m = samples[ix]
            require(m.source_window_id == block['window_id'] and m.source_date == block['date'] and m.split == block['split'], m.sample_id+' window')
            require(pref and m.aoi_prefix_point3_rows == pref and m.first_readable_delay_seconds == lm, m.sample_id+' AOI')
            entry = p['entry_offset_seconds'] + j*p['board_pitch_mm']/speed
            exit_time = entry + protocol['layout']['length_mm']/speed
            expected = [entry, exit_time, exit_time+p['snapshot_delay_after_exit_seconds'], exit_time+p['first_test_delay_after_exit_seconds']]
            actual = [(datetime.fromisoformat(t)-origin).total_seconds()
                      for t in [m.scenario_entry_at, m.scenario_exit_at, m.snapshot_at, m.initial_test_at]]
            require(max(abs(v-w) for v, w in zip(actual, expected)) < 1e-6 and actual[2] < actual[3], m.sample_id+' as-of')
            traces = json.loads(m.lineage)
            require(len(traces) == 4, m.sample_id+' trace')
            for k, rec in enumerate(traces):
                target = entry + positions[k]/speed
                i = int(np.searchsorted(offsets, target-lm, side='right'))-1
                lag = target-offsets[i]
                lag_min, lag_max = min(lag_min, lag), max(lag_max, lag)
                require(i >= 0 and lm <= lag <= p['maximum_matching_lag_seconds'] and target < actual[2], m.sample_id+' lag')
                require(rec['point']==k+1 and rows[i]['source_row']==rec['source_row'] and rows[i]['timestamp']==rec['source_timestamp']
                        and abs(rec['matching_lag_seconds']-lag)<1e-6 and abs(rec['expected_arrival_offset_seconds']-target)<1e-6, m.sample_id+' source')
                h = offsets.searchsorted(offsets[i]-p['trailing_seconds'])
                require(rec['trailing_source_rows']==[r['source_row'] for r in rows[h:i+1]] and i-h>=2, m.sample_id+' trailing rows')
                t, v = offsets[h:i+1], values[h:i+1, k]
                centered = t - t.mean()
                recalculated[ix, 3*k:3*k+3] = v[-1], v.std(), centered.dot(v-v.mean())/centered.dot(centered)
    require(np.allclose(features, recalculated, atol=1e-10, rtol=0), '12 feedback features')
    return dict(candidate_windows=sum(map(len, windows.values())), candidate_distinct_rows=len(observed), selected_windows=len(selected),
                checked_matches=len(samples)*4, checked_aoi_prefixes=len(selected), lag_range_seconds=[lag_min, lag_max],
                max_feedback_recalculation_error=float(np.max(np.abs(features-recalculated))))


def display_bits(frame):
    """D1-a ... D6-g index, unique canonical ascending order, no repeats."""
    bits=np.zeros((len(frame),42),dtype=np.uint8)
    pattern=re.compile(r'D([1-6])-([a-g])')
    for i,value in enumerate(frame.lcd_missing_positions.fillna('')):
        last=-1
        for token in (value.split(';') if value else []):
            m=pattern.fullmatch(token)
            require(m is not None, 'invalid position '+token)
            idx=7*(int(m[1])-1)+ord(m[2])-ord('a')
            require(idx>last, 'repeated or unsorted position '+token)
            bits[i,idx]=1
            last=idx
    return bits


def verify_domains(frame, contract, prefix=''):
    obs = contract['diagnosis_observations']
    v = frame[obs].to_numpy()
    require(np.isfinite(v).all(), 'nonfinite observations')
    mf = (np.abs(v[:, :10]) > np.array(contract['error_limits_pct'])).any(1)
    cf = v[:, 10] > 10
    lf = v[:, 11] > 0
    require(np.all((v[:, 10:] >= 0) & (v[:, 10:] <= [contract['comm_trials'],42]) & (np.floor(v[:,10:])==v[:,10:])), 'count range')
    require(np.array_equal(display_bits(frame).sum(1),v[:,11]), 'LCD positions/count')
    for key, flag in zip(['metering','communication','display','any'], [mf,cf,lf,mf|cf|lf]):
        require(np.array_equal(flag, frame[prefix+key+'_fail']), prefix+key)


def verify_evidence(d, confirm, tests, checks, repairs, codes, contract):
    failed = d[d.y_any_fail == 1].set_index('sample_id')
    confirm = confirm.set_index('sample_id')
    require(failed.index.equals(confirm.index), 'confirmation scope')
    for col in ['batch_id','split','confirmation_status','confirmed_cause_code','eligible_single_cause_label']:
        require(failed[col].equals(confirm[col]), col+' consistency')
    for frame in [checks, repairs, tests]:
        require(set(frame.sample_id)==set(failed.index), 'evidence IDs')
    require((confirm.enterprise_confirmed==0).all() and (checks.enterprise_confirmed==0).all()
            and (repairs.enterprise_confirmed==0).all() and (tests.enterprise_measured==0).all(), 'simulated evidence')
    verify_domains(tests, contract)
    require(tests.test_id.is_unique and repairs.repair_id.is_unique, 'duplicate evidence ID')
    diag = checks.pivot(index='sample_id', columns='check_target', values='positive')
    require(set(diag.columns)==set(codes) and diag.isin([0,1]).all().all(), 'check targets')
    pre = tests[tests.repair_attempt==0]
    post = tests[tests.repair_attempt>0]
    require((pre.groupby('sample_id').size()==2).all() and set(pre.sample_id)==set(failed.index), 'two pre repeats')
    domains = ['metering_fail','communication_fail','display_fail']
    stable = (pre.groupby('sample_id')[domains].min().loc[failed.index].to_numpy() >= failed[['y_'+v for v in domains]].to_numpy()).all(1)
    require(np.array_equal(stable, confirm.stable_original_domains), 'stable flags')
    require((pre.groupby('sample_id').any_fail.sum().loc[failed.index]==confirm.pre_retest_fail_count).all(), 'pre repeat flags')
    post_stats = post.groupby(['sample_id','repair_attempt']).any_fail.agg(['sum','size'])
    r = repairs.sort_values(['sample_id','attempt']).set_index(['sample_id','attempt'])
    require(r.index.is_unique and r.index.equals(post_stats.index) and (post_stats['size']==3).all()
            and np.array_equal(post_stats['sum'],r.post_fail_count), 'three post repeats per repair')
    require(np.array_equal(r.outcome=='恢复', r.post_fail_count==0), 'repair recovery')
    require((r.groupby(level=0).size().loc[failed.index]==confirm.repair_attempts).all()
            and (r.groupby(level=0).post_fail_count.last().loc[failed.index]==confirm.final_post_fail_count).all(), 'repair summary')
    first = r.xs(1,level=1).loc[failed.index]
    positive = np.array([diag.at[uid, cause] for uid,cause in first.repair_target.items()])==1
    eligible = stable & positive & (confirm.repair_attempts.to_numpy()==1) & (first.post_fail_count.to_numpy()==0) & first.co_intervention_target.isna().to_numpy()
    # Independent of generator and legacy candidate_mask: derive support from
    # the three actual response equations (error, frame count, missing segments).
    affected = {'CT_CALIBRATION':1,'SAMPLING_SOLDER':1,'PCB_RESIDUE':1,
                'RS485_JOINT':2,'LCD_CONTACT':4,'POWER_SUPPLY':7,'RS485_DEVICE':2,'LCD_DRIVER':4}
    flags = failed[['y_'+k for k in domains]].to_numpy() @ [1,2,4]
    compatible = (first.repair_target.map(affected).to_numpy() & flags)==flags
    conflict = eligible & ~compatible
    require(np.array_equal(compatible,confirm.first_action_covers_initial_domains) and
            np.array_equal(conflict,confirm.isolated_recovery_domain_conflict) and
            confirm.loc[conflict,'confirmed_cause_code'].isna().all() and
            confirm.loc[conflict,'confirmation_status'].eq('改善待确认').all(), 'domain conflict handling')
    eligible &= compatible
    require(np.array_equal(eligible, confirm.eligible_single_cause_label) and np.array_equal(eligible, confirm.confirmation_status=='单因证据支持')
            and np.array_equal(first.repair_target[eligible], confirm.confirmed_cause_code[eligible]), 'single-evidence derivation')
    require((d.loc[d.y_any_fail==0,'eligible_single_cause_label']==0).all() and d.loc[d.y_any_fail==0,'confirmed_cause_code'].isna().all(), 'passes unlabeled')
    return dict(diagnostic_checks=len(checks), repair_actions=len(r), pre_repeats=len(pre), post_repeats=len(post),
                supported_single=int(eligible.sum()), incompatible_recoveries=int(conflict.sum()), confirmed_by_enterprise=0)


def detailed_evidence(d, confirms, tests, checks, repairs, contract):
    """Cross-check ordered pre/post trials, action outcome thresholds and all evidence statuses."""
    f = d.loc[d.y_any_fail.eq(1)].set_index('sample_id')
    require(tests.batch_id.equals(tests.sample_id.map(f.batch_id)), 'mismatched retest batch')
    require(tests.comm_trials.eq(contract['comm_trials']).all() and
            np.allclose(tests.comm_success_rate,1-tests.comm_failures/tests.comm_trials,rtol=0,atol=1e-12),
            'retest communication rate')
    require(tests.lcd_expected_segments.eq(42).all(), 'retest segment count')
    require(checks.event_order.eq(110).all(), 'diagnostic order')
    require(repairs.event_order.eq(120+20*(repairs.attempt-1)).all(), 'repair order')
    require(repairs.groupby('sample_id').cumcount().add(1).eq(repairs.attempt).all(), 'non-contiguous attempts')
    require(not repairs.duplicated(['sample_id','repair_target']).any(), 'repeated target')
    require((repairs.co_intervention_target.isna() |
             (repairs.repair_target.eq('SAMPLING_SOLDER') & repairs.co_intervention_target.eq('PCB_RESIDUE'))).all(), 'co-intervention')
    order = tests.groupby(['sample_id','repair_attempt']).cumcount()
    expected_order=np.where(tests.repair_attempt.eq(0),101,121+20*(tests.repair_attempt-1))+order
    require(np.array_equal(expected_order,tests.event_order), 'retest chronology')
    x = tests[contract['diagnosis_observations']].to_numpy()
    burden = (np.abs(x[:,:10])/contract['error_limits_pct']).max(1)+x[:,10]/10+x[:,11]
    burden_by_step = tests.assign(burden=burden).groupby(['sample_id','repair_attempt']).burden.mean()
    idx = pd.MultiIndex.from_arrays([repairs.sample_id,repairs.attempt])
    current=burden_by_step.loc[idx].to_numpy()
    prev=burden_by_step.loc[pd.MultiIndex.from_arrays([repairs.sample_id,repairs.attempt-1])].to_numpy()
    outcome=np.where(repairs.post_fail_count.eq(0),'恢复',np.where(current<.8*prev,'部分改善','未明显改善'))
    require(np.array_equal(outcome,repairs.outcome), 'repair burden/recovery classification')
    require(not ((repairs.outcome=='恢复') & repairs.duplicated('sample_id',keep='last')).any(), 'post-recovery action')
    positive=checks.set_index(['sample_id','check_target']).positive
    a=repairs.copy()
    a['positive']=positive.loc[pd.MultiIndex.from_arrays([a.sample_id,a.repair_target])].to_numpy()
    a['benefit']=a.outcome.isin(['部分改善','恢复'])
    support=a.loc[a.benefit & a.positive.eq(1)].groupby('sample_id').repair_target.agg(list)
    benefit=a.groupby('sample_id').benefit.any()
    for c in confirms.itertuples(index=False):
        supported=support.get(c.sample_id,[])
        if c.eligible_single_cause_label:
            continue
        if c.repair_attempts>1 and c.final_post_fail_count==0 and len(supported)>1 and c.stable_original_domains:
            require(c.confirmation_status=='多因素证据支持' and c.confirmed_cause_code==';'.join(supported), c.sample_id+' multiple support')
        else:
            require(c.confirmation_status==('改善待确认' if benefit[c.sample_id] else '未确认') and pd.isna(c.confirmed_cause_code), c.sample_id+' inconclusive')
    return dict(action_outcomes_checked=len(outcome),retest_orders_checked=len(tests),
                statuses=confirms.confirmation_status.value_counts().to_dict())


def compare_versions(old, d, mapping, contract, packed, protocol, latent):
    """Pair old and new by proposal and batch order after verifying identical source assignments."""
    old_contract=load(old/'model_contract.json')
    for key in ['manufacturing_features','diagnosis_observations','causes','error_limits_pct','comm_trials']:
        require(old_contract[key]==contract[key], 'different contract for '+key)
    hashes=load(old/'data_hashes.json')
    for key in ['production.csv','source_mapping.csv','frames_audit_only.csv','latent_audit_only.csv']:
        require(digest(old/key)==hashes[key], 'previous '+key+' changed')
    prev=pd.read_csv(old/'production.csv',float_precision='round_trip')
    prev_map=pd.read_csv(old/'source_mapping.csv',float_precision='round_trip')
    prev_frames=pd.read_csv(old/'frames_audit_only.csv')
    prev_latent=pd.read_csv(old/'latent_audit_only.csv',float_precision='round_trip')
    stable_states=[c for c in prev_latent.columns if 'LCD' not in c and c not in ['sample_id','truth_only']]
    require(prev_latent.sample_id.equals(prev.sample_id) and prev_latent[stable_states].equals(latent[stable_states]),
            'paired non-display hidden states')
    require(len(prev)==len(d)==len(prev_map), 'previous sample count mismatch')
    require(prev_frames.sample_id.equals(prev.sample_id) and
            prev_frames.frame_losses_hex.equals(packed.frame_losses_hex),'non-identical first-test communication frames')
    prior=load(old/'effective_protocol.json')
    for k in ['seed','virtual_batches','units_per_virtual_batch','layout','virtual_transport','thermal_model','communication']:
        require(prior[k]==protocol[k], 'non-display generator settings differ for '+k)
    for key in ['sample_id','batch_id']:
        require(prev[key].str.replace('SIM72-', 'SIM73-',regex=False).equals(d[key]), 'paired '+key)
        require(prev_map[key].equals(prev[key]), 'old mapping '+key)
    paired=['split','source_window_id','source_date','source_background_meter','source_ct','source_crystal',
            'scenario_entry_at','scenario_exit_at','snapshot_at','initial_test_at','lineage']
    require(mapping[paired].equals(prev_map[paired]), 'paired source or timing mismatch')
    def differences(fields):
        return {k:int((~(d[k].eq(prev[k]) | (d[k].isna() & prev[k].isna()))).sum()) for k in fields}
    mf=contract['manufacturing_features']
    fixed=[k for k in contract['diagnosis_observations'] if k!='lcd_missing_segments']+['y_metering_fail','y_communication_fail']
    delta=differences(mf)
    nonlcd_diff=differences(fixed)
    evidence=differences(['lcd_missing_segments','lcd_missing_positions','y_display_fail','y_any_fail','confirmed_cause_code','confirmation_status','eligible_single_cause_label'])
    eligible=prev.eligible_single_cause_label.eq(1) & d.eligible_single_cause_label.eq(1)
    shared=eligible & prev.confirmed_cause_code.eq(d.confirmed_cause_code)
    reassign=eligible & ~shared
    changed=(prev.y_display_fail.ne(d.y_display_fail) | prev.lcd_missing_positions.fillna('').ne(d.lcd_missing_positions.fillna('')))
    unchanged_nonlcd=~prev.y_display_fail.astype(bool)&~d.y_display_fail.astype(bool)
    group=unchanged_nonlcd&prev.y_any_fail.eq(1)
    result=dict(reference=old.name, paired_units=len(d), source_and_timing_aligned=True, changed_manufacturing_counts=delta,
                unchanged_manufacturing_fields=sum(v==0 for v in delta.values()),
                unchanged_nondisplay_latent_fields=stable_states,
                unchanged_communication_frames=len(packed)*contract['comm_trials'],
                changed_nondisplay_counts=nonlcd_diff,nondisplay_unchanged=not any(nonlcd_diff.values()),
                changed_display_and_evidence_counts=evidence,initial_display_changed_units=int(changed.sum()),
                display_transitions_0_to_1=int((prev.y_display_fail.eq(0)&d.y_display_fail.eq(1)).sum()),
                display_transitions_1_to_0=int((prev.y_display_fail.eq(1)&d.y_display_fail.eq(0)).sum()),
                display_transitions_1_to_1=int((prev.y_display_fail.eq(1)&d.y_display_fail.eq(1)).sum()),
                paired_single_unchanged_cause=int(shared.sum()),paired_single_changed_cause=int(reassign.sum()),
                paired_single_changed_cause_with_no_initial_display_failure=int((reassign&group).sum()),
                evidence_change_note='Post-test evidence may change even with identical first tests because display is also reevaluated during repair.')
    return result


def check_code(frozen):
    """Audit data access and identify the precise generation/evidence call sites."""
    source=(SRC/'generator.py').read_text(encoding='utf-8-sig')
    tree=ast.parse(source)
    funcs={node.name:node for node in tree.body if isinstance(node,ast.FunctionDef)}
    declared={Path(k).resolve():v for k,v in frozen['code_and_reference_hashes'].items()}
    require(all((SRC/k).resolve() in declared for k in ['generator.py','reflow_source.py','protocol.json','communication.py','display.py']),
            'missing generator fingerprints')
    forbidden={'read_csv','read_excel','read_parquet','load_state_dict','predict','predict_proba','read_pickle',
               'read_sql','loadtxt','genfromtxt','read_feather'}
    comm_tree=ast.parse((SRC/'communication.py').read_text(encoding='utf-8-sig'))
    lcd_tree=ast.parse((SRC/'display.py').read_text(encoding='utf-8-sig'))
    calls=[item for source in (tree,comm_tree,lcd_tree) for item in ast.walk(source) if isinstance(item,ast.Call)]
    require(not any(isinstance(item.func,ast.Attribute) and item.func.attr in forbidden for item in calls),
            'unexpected table/model input in generator')
    def lines(name):
        return [node.lineno for node in ast.walk(funcs['generate']) if isinstance(node,ast.Call)
                and isinstance(node.func,ast.Name) and node.func.id==name]
    require(len(lines('propose'))==len(lines('evidence'))==1 and lines('propose')[0] < lines('evidence')[0],
            'proposal / evidence call flow')
    parameters=[a.arg for a in funcs['propose'].args.args]
    require(not set(parameters).intersection(['confirmed_cause_code','label','target','score','repair','diagnosis',
            'eligible_single_cause_label','split','uid','sample_id','y','truth','first','oracle']), 'outcome argument')
    return dict(generator_sha256=digest(SRC/'generator.py'),communication_sha256=digest(SRC/'communication.py'),
                display_sha256=digest(SRC/'display.py'),proposal_parameters=parameters,
                proposal_line=lines('propose')[0],evidence_line=lines('evidence')[0],
                no_external_table_or_prediction_calls_detected=True)


def audit(root, report, smoke=False):
    protocol = load(root/'effective_protocol.json')
    frozen = load(root/'generation_frozen.json')
    hashes = load(root/'data_hashes.json')
    contract = load(root/'model_contract.json')
    meta = load(root/'feedback/feedback_manifest.json')
    summary = load(root/'summary.json')
    require(digest(root/'protocol.json') == digest(SRC/'protocol.json'), 'protocol copy')
    original = load(root/'protocol.json')
    if smoke:
        original['virtual_batches'] = {'train': 3, 'validation': 2, 'test': 2}
    require(protocol == original, 'effective protocol')
    require(all(digest(path)==h for path,h in frozen['code_and_reference_hashes'].items()), 'frozen dependencies')
    require(set(hashes)=={p.name for p in root.glob('*.csv')} and all(digest(root/name)==h for name,h in hashes.items()), 'CSV hashes')
    require(frozen['source_xlsx_sha256']==meta['source_sha256'] and frozen['layout_pdf_sha256']==meta['layout_sha256'], 'source fingerprints')
    report['version'] = protocol['version']
    report['generation_flow'] = check_code(frozen)
    report['hashes'] = dict(csv_checked=len(hashes), frozen_files_checked=len(frozen['code_and_reference_hashes']),
                            additional_fingerprints={k:digest(root/k) for k in ['effective_protocol.json','summary.json','model_contract.json','data_hashes.json']})
    def csv(name):
        return pd.read_csv(root/(name+'.csv'), encoding='utf-8-sig', float_precision='round_trip')
    d, mapping, oracle, latent = [csv(k) for k in ['production','source_mapping','oracle_audit_only','latent_audit_only']]
    expected = protocol['virtual_batches']
    units = protocol['units_per_virtual_batch']
    require(smoke or expected=={'train':500,'validation':125,'test':125}, 'expected full date-isolated splits')
    require(units==20 and protocol['seed']==frozen['seed'] and frozen['frozen_before_generation'] and
            not frozen['historical_dataset_files_rewritten'] and not frozen['historical_313_used_for_generation'] and
            protocol.get('performance_target') is None and summary.get('performance_target') is None, 'fixed generator settings')
    require(protocol['version']==summary['version']==frozen['version']==contract['version'], 'version mismatch')
    require(not list(root.glob('optional_assay*')), 'optional assay data found')
    n = sum(expected.values()) * units
    require(n == len(d) == summary['units'] == summary['proposals'] and all(summary[k]==0 for k in ['outcome_rejections','root_cause_rejections','repair_outcome_rejections']), 'proposal counts')
    require(d.sample_id.tolist()==[f'SIM73-U{i+1:06d}' for i in range(n)] and d.batch_id.tolist()==[f'SIM73-B{i//units+1:04d}' for i in range(n)], 'sequential proposals')
    require(d.groupby('split').batch_id.nunique().to_dict()==expected and d.groupby('batch_id').split.nunique().eq(1).all(), 'batch split')
    require(d[['sample_id','batch_id','split']].equals(mapping[['sample_id','batch_id','split']]) and all(d.sample_id.equals(a.sample_id) for a in [oracle,latent]), 'linked IDs')
    require(mapping.simulated_link.eq(True).all() and mapping.product_link_measured.eq(False).all() and d.enterprise_measured.eq(0).all()
            and d.provenance.eq('设备反馈约束的半合成电表履历').all() and mapping.source_xlsx_sha256.eq(meta['source_sha256']).all(), 'provenance')
    report['proposals'] = dict(n=n, declared_rejections=0, contiguous_ids=True, product_link_measured=False)
    for col in ['source_window_id','source_date','source_background_meter','source_ct','source_crystal']:
        require(mapping.groupby(col).split.nunique().eq(1).all() and mapping.groupby('batch_id')[col].nunique().eq(1).all(), col+' split')
    require(mapping.source_window_id.nunique()==sum(expected.values()), 'distinct equipment windows')
    dates = mapping.groupby('split').source_date.agg(['min','max'])
    require(dates.loc['train','max'] < dates.loc['validation','min'] <= dates.loc['validation','max'] < dates.loc['test','min'], 'date ordering')
    x,o = [contract[k] for k in ['manufacturing_features','diagnosis_observations']]
    wl = contract['model_input_whitelist']
    require((len(x),len(o),len(set(x+o)))==(36,12,48) and wl['preinspection_risk']==x and
            wl['posttest_diagnosis_common_budget']==x+o and not contract.get('optional_assay_features') and
            all(v in [x,x+o] for v in wl.values()), 'whitelists')
    require(not set(x+o).intersection(contract['model_input_exclusions']+contract['forbidden_inputs']) and
            not contract['oracle_training_allowed'], 'excluded fields')
    require(np.isfinite(d[x+o].to_numpy()).all() and np.isfinite(latent.drop(columns='sample_id').to_numpy()).all(), 'finite features')
    require(oracle.truth_only.eq(1).all() and latent.truth_only.eq(1).all(), 'audit-only')
    report['whitelists'] = dict(manufacturing=len(x), observation=len(o), optional_only=0, train_constants=[k for k in x+o if d.loc[d.split=='train',k].nunique()==1])
    report['feedback'] = check_feedback(root, protocol, d, mapping, x, meta)
    verify_domains(d,contract,'y_')
    packed=csv('frames_audit_only')
    require(d.sample_id.equals(packed.sample_id) and contract['comm_trials']==200 and
            packed.frame_losses_hex.str.fullmatch('[0-9a-f]{50}').all(),'frame encoding')
    frames=np.unpackbits(np.frombuffer(bytes.fromhex(''.join(packed.frame_losses_hex)),dtype=np.uint8)).reshape(len(d),200)
    require(np.array_equal(frames.sum(1),d.comm_failures),'frame count')
    require('frame_losses_hex' in contract['forbidden_inputs'], 'frame positions excluded')
    report['frames']=dict(rows=len(packed),checked_frame_count=frames.size,total_first_test_losses=int(frames.sum()))
    codes = contract['causes']
    records = [csv(k) for k in ('confirmation','retests','diagnostic_checks','repair')]
    report['evidence'] = verify_evidence(d,*records,codes,contract)
    report['evidence'].update(detailed_evidence(d,*records,contract))
    require('lcd_missing_positions' in contract['forbidden_inputs'] and
            'lcd_missing_positions' in contract['model_input_exclusions'], 'position list must be excluded')
    lcd_first=display_bits(d)
    lcd_retests=display_bits(records[1])
    report['display']=dict(positions='D1-a to D6-g',input='count only',checked_first_bits=lcd_first.size,
                            checked_retest_bits=lcd_retests.size,missing_first=int(lcd_first.sum()),
                            missing_retest=int(lcd_retests.sum()),missing_first_per_position=lcd_first.sum(0).tolist(),
                            initial_count_histogram=d.lcd_missing_segments.astype(int).value_counts().sort_index().to_dict())
    if not smoke:
        report['paired'] = compare_versions(DEFAULT_PREVIOUS,d,mapping,contract,packed,protocol,latent)
        require(report['paired']['nondisplay_unchanged'] and report['paired']['unchanged_manufacturing_fields']==36,
                'manufacturing or non-display first tests changed')

    report['splits'] = {}
    supported = d.eligible_single_cause_label.eq(1)
    require(int(supported.sum())==summary['eligible_single_cause_labels'] and int(d.y_any_fail.sum())==summary['failed'], 'summary counts')
    for split in expected:
        section = d.split==split
        sub = d.loc[section]
        sm = mapping.loc[section]
        eligible = sub[sub.eligible_single_cause_label==1]
        report['splits'][split] = dict(total=len(sub), batches=sub.batch_id.nunique(), dates=sm.source_date.nunique(), first_date=sm.source_date.min(), last_date=sm.source_date.max(),
                                        background_meters=sm.source_background_meter.nunique(), ct_sources=sm.source_ct.nunique(),
                                        events=sub.filter(regex='^y_').sum().to_dict(), single=len(eligible),
                                        single_batches=eligible.batch_id.nunique(), partial=int(sub.y_any_fail.sum()-len(eligible)),
                                        support=eligible.confirmed_cause_code.value_counts().reindex(codes,fill_value=0).to_dict())
    agreement = pd.DataFrame(0,index=codes,columns=['same_unique','included_multiple','no_sufficient','different_nonempty'])
    for label, counter in zip(d.loc[supported,'confirmed_cause_code'], oracle.loc[supported,'oracle_single_sufficient_codes'].fillna('')):
        allowed = set(counter.split(';')) if counter else set()
        kind = ('same_unique' if len(allowed)==1 else 'included_multiple') if label in allowed else ('different_nonempty' if allowed else 'no_sufficient')
        agreement.at[label,kind] += 1
    report['counterfactual_audit'] = dict(explanation='对首检同轮理想单项干预集合，仅核对模拟维修证据是否也在集合内。无充分项不等于标注错误，理想干预不用于模型。', total=agreement.sum().to_dict(), by_class=agreement.to_dict('index'))
    report['passed']=True


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DEFAULT_NEW)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    result = dict(passed=False, smoke=args.smoke)
    try:
        audit(args.data,result,args.smoke)
    except Exception as exc:
        result['failure'] = str(exc)
        raise
    finally:
        payload = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False,default=lambda n:n.item())
        (DEST/('smoke_report.json' if args.smoke else 'audit_report.json')).write_text(payload,encoding='utf8')
        print(payload)





