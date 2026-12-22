"""Continuous forward histories constrained by real four-point feedback.

This is a separately versioned semi-synthetic research generator. It neither
rewrites historical records nor updates any deployed model or database.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

from communication import Process, interface_state
from display import assemble
from reflow_source import aligned_feedback, build_feedback, sha256, write_json

HERE = Path(__file__).resolve().parent


def legacy_module(root):
    root = Path(root)
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('meter_v6_frozen_reference', root / 'generate_v6.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.init_sources()
    return module


def propose(rng, b, feedback, reference, g, protocol):
    """One uninterrupted proposal, with no desired outcome or class argument."""
    _, background, _, ac, _, _, _, _, _ = g.SOURCE
    risk = rng.random(8) < g.sigmoid(-3.35 + .40 * b['q'])
    ct = b['curves'].copy()
    ct[:, :, 0] += rng.normal(0, .07) + rng.normal(0, .025, (2, 3))
    ct[:, :, 1] += rng.normal(0, 1.) + rng.normal(0, .3, (2, 3))
    ct[:, :, 0] += risk[0] * rng.choice([-1, 1]) * rng.uniform(.35, 1.7)
    ct[:, :, 1] += risk[0] * rng.choice([-1, 1]) * rng.uniform(2, 12)
    measured_ct = b['curves'].copy() + rng.normal(0, [.035, .45], (2, 3, 2))
    gain = -(measured_ct[0, 2, 0] - ac[b['source_ct'], 0, 2, 0]) + b['cal_bias'] + rng.normal(0, .035)
    phase = -(measured_ct[0, 2, 1] - ac[b['source_ct'], 0, 2, 1]) + rng.normal(0, .7)
    gain += risk[0] * rng.normal(0, .18)

    # A dimensionless, uncalibrated latent exposure proxy. Equipment feedback
    # is not called a board or joint temperature anywhere in the output.
    thermal = protocol['thermal_model']
    feedback_deficit = reference[2] - feedback['reflow_point_3_feedback_reference']
    thermal_risk = (feedback_deficit + rng.normal(0, thermal['latent_local_noise_scale'])) / thermal['feedback_deficit_scale']
    oxidation = rng.lognormal(-.2, .65)
    weak = rng.random() < g.sigmoid(-3.15 + .65 * thermal_risk + .7 * b['paste'] + .6 * oxidation) or risk[1]
    solder = rng.lognormal(-.25, .55) if weak else rng.lognormal(-4.1, .4)
    residue = b['residue'] * rng.lognormal(0, .75) + risk[2] * rng.uniform(.18, .85)
    susceptibility = rng.lognormal(-.05, .55)
    leakage = max(0, residue - .16) * susceptibility
    cfg = protocol['communication']
    memory = rng.uniform(*cfg['memory_bounds'])
    local_wetting = rng.normal()
    offset = b['offset'] + rng.normal(0, .018)
    line_draw, compression = rng.random(), rng.normal()
    power = max(0, .52 - b['power_lot_margin'] - rng.normal(0, .13)) * 1.8 + risk[5] * rng.lognormal(-.25, .5)
    rs_joint, device, stress, margin = interface_state(b, local_wetting, offset, rng.normal(), rng.normal(), cfg)
    fit_error, part_error = rng.normal(size=2)
    # Jump to an isolated substream for fixed COM, SEG and cell tolerances.
    # Do not advance the sequence used for the non-display comparison.
    channel_rng = np.random.Generator(rng.bit_generator.jumped())
    contact, driver, lcd = assemble(b, line_draw, compression, fit_error, part_error,
                                    channel_rng, protocol['display'])
    direction = int(rng.integers(2))
    # g.CURRENT is a relative-current coordinate, not amperes. Values above
    # the three available anchors retain the legacy endpoint convention.
    ratio = np.interp(g.CURRENT, [.05, .2, 1], ct[direction, :, 0]) - ac[b['source_ct'], 0, 2, 0] + gain
    phase_curve = np.interp(g.CURRENT, [.05, .2, 1], ct[direction, :, 1]) - ac[b['source_ct'], 0, 2, 1] + phase
    base = background[b['source_meter']][0] + rng.normal(0, .025) + rng.normal(0, .015, 10)
    defect = np.array([1., solder, leakage, rs_joint, contact, power, device, driver])
    actual = dict(contact_memory=memory, healthy_reserve=max(margin, cfg['nominal_reserve']),
                  ratio=ratio, phase=phase_curve, base=base, defect=defect,
                  solder_curve=(.40 + .60 * (g.CURRENT / 12) ** rng.uniform(.12, .55)) * (1 + rng.uniform(-.12, .20) * np.tile([0, 1], 5)),
                  leakage_curve=rng.uniform(.08, .30) + (1 - rng.uniform(.08, .30)) * (.05 / g.CURRENT) ** rng.uniform(.30, .85),
                  leak_sign=int(rng.choice([-1, 1])), solder_scale=float(rng.uniform(.75, 1.65)),
                  power_sign=int(rng.choice([-1, 1])), measurement_multiplier=1.,
                  intermittency=rng.uniform(.15, .75, 8),
                  **lcd)
    # Consume the three old random subset draws solely for common random
    # numbers with v7.2. Their values never enter the simulated display.
    for _ in range(3):
        rng.choice(42, int(rng.integers(1,6)), replace=False)
    features = dict(feedback)
    features.update(conveyor_scenario_cm_min=protocol['virtual_transport']['speed_cm_min'],
                    placement_offset_sim_mm=round(float(b['offset'] + rng.normal(0, .008)), 3))
    for d, dn in enumerate(['up', 'down']):
        for j, name in enumerate(['005', '020', '100']):
            features[f'ct_{dn}_{name}_ratio_sim_pct'] = round(float(measured_ct[d, j, 0]), 4)
            features[f'ct_{dn}_{name}_phase_sim_arcmin'] = round(float(measured_ct[d, j, 1]), 2)
    features.update(gain_compensation_increment_sim_pct=round(float(gain), 4),
                    phase_compensation_increment_sim_arcmin=round(float(phase), 2),
                    reference_ct_ratio_pct=float(ac[b['source_ct'], 0, 2, 0]),
                    reference_ct_phase_arcmin=float(ac[b['source_ct'], 0, 2, 1]),
                    cleaning_ionic_measurement_sim_ug_cm2=b['ionic'], aoi_wetting_fraction_sim=round(b['aoi'], 3),
                    solder_paste_lot_activity_proxy=round(float(np.clip(.80 - .08 * b['paste'] + rng.normal(0, .06), 0, 1)), 3),
                    power_incoming_lot_margin_proxy=round(float(np.clip(b['power_lot_margin'] + rng.normal(0, .07), 0, 1)), 3),
                    rs485_incoming_lot_margin_proxy=round(float(np.clip(b['rs_lot_margin'] + rng.normal(0, .07), 0, 1)), 3),
                    lcd_incoming_lot_margin_proxy=round(float(np.clip(b['lcd_lot_margin'] + rng.normal(0, .07), 0, 1)), 3))
    latent = dict(lcd_line=lcd['lcd_line'], lcd_fit_mm=lcd['lcd_fit_mm'], lcd_stress=lcd['lcd_stress'],
                  lcd_reserve=lcd['lcd_reserve'], lcd_lot_reserve=b['lcd_lot_margin'],
                  contact_memory=memory, joint_stress=stress, device_reserve=margin,
                  rs_lot_reserve=b['rs_lot_margin'], paste_stress=b['paste'],
                  thermal_deviation_proxy=thermal_risk, local_residue_proxy=residue,
                  local_susceptibility=susceptibility, local_offset_sim_mm=offset,
                  **{f'latent_{code}': float(v) for code, v in zip(g.CODES, defect)},
                  **{f'excursion_{code}': int(v) for code, v in zip(g.CODES, risk) if code not in (g.CODES[3],g.CODES[4],g.CODES[6],g.CODES[7])})
    return actual, features, latent


def single_cause_mask(first, g):
    """A sole cause needs a modeled effect on all initially failed domains.

    Unlike a repair candidate (union), a single explanation must pass the
    intersection. No individual latent state or ideal intervention is read.
    """
    domains = ('metering_fail', 'communication_fail', 'display_fail')
    masks = [g.candidate_mask({k: k == domain for k in domains})
             for domain in domains if first[domain]]
    return np.logical_and.reduce(masks) if masks else np.zeros(len(g.CODES), dtype=bool)


def evidence(uid, bid, split, actual, first, features, rng, g):
    """Do not treat an unrelated repair followed by recovery as single-cause evidence."""
    pre = [g.evaluate(actual, g.make_round(rng)) for _ in range(2)]
    retests = [g.record(uid, bid, value, f'{uid}-PRE{k+1}', 101+k, '维修前复测', 'post_t0_evidence')
               for k, value in enumerate(pre)]
    diagnostics, repairs, positives = [], [], []
    mask = g.candidate_mask(first)
    for k in range(8):
        probability = g.C['diagnostic_detect_probability'] if g.mechanism_strength(actual, k) > (.65 if k == 0 else .32) else g.C['diagnostic_false_positive_probability']
        positive = bool(rng.random() < probability)
        positives.append(positive)
        diagnostics.append(dict(sample_id=uid, event_order=110, check_target=g.CODES[k],
                                check_method=g.CHECKS[k], positive=int(positive),
                                enterprise_confirmed=0, record_origin='simulated_imperfect_local_check'))
    score = .2 + 2 * np.array(positives) + 1.3 * mask + rng.uniform(0, .30, 8)
    score[0] += .25 * abs(features['gain_compensation_increment_sim_pct'])
    score[1] += .35 * (1 - features['aoi_wetting_fraction_sim'])
    score[2] += .4 * features['cleaning_ionic_measurement_sim_ug_cm2']
    factors, performed, before = np.ones(8), [], pre
    for attempt, k in enumerate(np.argsort(-score)[:g.C['repair_attempts_max']], 1):
        efficacy = float(rng.uniform(*g.C['repair_efficacy_range']))
        if rng.random() < g.C['repair_ineffective_probability']:
            efficacy = float(rng.uniform(*g.C['repair_ineffective_efficacy_range']))
        factors[k] *= 1 - efficacy
        co = -1
        if k == 1 and rng.random() < .25:
            co = 2
            factors[2] *= rng.uniform(.70, .95)
        after = [g.evaluate(actual, g.make_round(rng), factors) for _ in range(3)]
        before_burden = float(np.mean([v['burden'] for v in before]))
        after_burden = float(np.mean([v['burden'] for v in after]))
        failures = sum(v['any_fail'] for v in after)
        outcome = '恢复' if failures == 0 else '部分改善' if after_burden < .8 * before_burden else '未明显改善'
        repairs.append(dict(sample_id=uid, repair_id=f'{uid}-R{attempt}', event_order=120+20*(attempt-1),
                            attempt=attempt, repair_target=g.CODES[k], repair_action=g.ACTIONS[k],
                            co_intervention_target=g.CODES[co] if co >= 0 else None,
                            outcome=outcome, post_fail_count=failures, enterprise_confirmed=0))
        retests.extend(g.record(uid, bid, v, f'{uid}-R{attempt}-POST{r+1}', 121+20*(attempt-1)+r,
                                '维修后复测', 'confirmation_evidence', attempt) for r, v in enumerate(after))
        performed.append(dict(k=int(k), positive=positives[k], co=co, failures=failures, outcome=outcome))
        before = after
        if failures == 0:
            break
    stable = all(all(not first[domain] or v[domain] for domain in ['metering_fail', 'communication_fail', 'display_fail']) for v in pre)
    supported = [v['k'] for v in performed if v['positive'] and v['outcome'] in ['恢复', '部分改善']]
    isolated = (len(performed) == 1 and performed[0]['failures'] == 0 and
                performed[0]['positive'] and performed[0]['co'] < 0 and stable)
    compatible = bool(single_cause_mask(first, g)[performed[0]['k']])
    if isolated and compatible:
        status, confirmed, eligible = '单因证据支持', g.CODES[performed[0]['k']], 1
    elif len(performed) > 1 and performed[-1]['failures'] == 0 and len(supported) > 1 and stable:
        status, confirmed, eligible = '多因素证据支持', ';'.join(g.CODES[k] for k in supported), 0
    elif any(v['outcome'] in ['恢复', '部分改善'] for v in performed):
        status, confirmed, eligible = '改善待确认', None, 0
    else:
        status, confirmed, eligible = '未确认', None, 0
    confirmation = dict(sample_id=uid, batch_id=bid, split=split, confirmation_status=status,
                        confirmed_cause_code=confirmed, eligible_single_cause_label=eligible,
                        stable_original_domains=int(stable), pre_retest_fail_count=sum(v['any_fail'] for v in pre),
                        first_action_covers_initial_domains=int(compatible),
                        isolated_recovery_domain_conflict=int(isolated and not compatible),
                        repair_attempts=len(performed), final_post_fail_count=performed[-1]['failures'],
                        enterprise_confirmed=0)
    return confirmation, diagnostics, repairs, retests


def freeze_protocol(output, source, layout_source, legacy_root, protocol, protocol_path):
    paths = [Path(protocol_path).resolve()] + [HERE / name for name in ['generator.py', 'reflow_source.py', 'communication.py', 'display.py']]
    paths.extend([Path(legacy_root) / name for name in ['generate_v6.py', 'source_reader.py', 'protocol.json', 'source_split_reference.json']])
    paths.extend(sorted((Path(legacy_root) / 'sources').glob('*.xlsx')))
    manifest = dict(version=protocol['version'], seed=protocol['seed'], performance_target=None,
                    frozen_before_generation=True, code_and_reference_hashes={str(p): sha256(p) for p in paths},
                    source_xlsx_sha256=sha256(source), layout_pdf_sha256=sha256(layout_source),
                    historical_dataset_files_rewritten=False, historical_313_used_for_generation=False)
    write_json(output / 'generation_frozen.json', manifest)
    shutil.copy2(protocol_path, output / 'protocol.json')


def generate(source, layout_source, legacy_root, output, protocol_path=HERE / 'protocol.json', smoke=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be empty. Existing research data will not be overwritten.')
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(protocol_path).read_text(encoding='utf-8'))
    if smoke:
        protocol = {**protocol, 'virtual_batches': {'train': 3, 'validation': 2, 'test': 2}}
    g = Process(legacy_module(legacy_root), protocol['communication'],protocol['display'])
    freeze_protocol(output, source, layout_source, legacy_root, protocol, protocol_path)
    write_json(output / 'effective_protocol.json', protocol)
    windows, feedback_manifest = build_feedback(source, output / 'feedback', protocol, layout_source)
    selection_rng = np.random.default_rng(protocol['seed'])
    selected = []
    for split, count in protocol['virtual_batches'].items():
        available = [w for w in windows if w['split'] == split]
        if len(available) < count:
            raise ValueError(f'{split} has {len(available)} distinct windows, requires {count}')
        index = sorted(selection_rng.choice(len(available), count, replace=False))
        selected.extend(available[i] for i in index)
    source_split = json.loads((Path(legacy_root) / 'source_split_reference.json').read_text(encoding='utf-8'))
    pools = {split: sorted((s for s, sp in source_split.items() if sp == split), key=int) for split in protocol['virtual_batches']}
    components = {'train': list(range(6)), 'validation': [6, 7], 'test': [8, 9]}
    reference = feedback_manifest['training_reference_medians']
    units, source_map, latents, confirmations, diagnostics, repairs, retests, oracle = [], [], [], [], [], [], [], []
    frames = []
    mfg_features = None
    split_batches = Counter()
    for bi, window in enumerate(selected):
        split = window['split']
        local_batch = split_batches[split]
        split_batches[split] += 1
        bid = f'SIM73-B{bi+1:04d}'
        recipe_rng = np.random.default_rng(np.random.SeedSequence([protocol['seed'], bi, 1]))
        b = g.batch_recipe(recipe_rng, bid, split, pools[split][local_batch % len(pools[split])],
                           components[split][local_batch % len(components[split])], components[split][(local_batch+1) % len(components[split])])
        b['speed'] = protocol['virtual_transport']['speed_cm_min']
        # A batch-level proxy may only use records available to its first board.
        p = protocol['virtual_transport']
        start = pd.Timestamp(window['rows'][0]['timestamp'])
        cutoff = start + pd.Timedelta(seconds=p['entry_offset_seconds'] - p['logging_delay_seconds'])
        prefix = [r for r in window['rows'] if pd.Timestamp(r['timestamp']) <= cutoff]
        if not prefix:
            raise ValueError('Missing feedback prior to first board entry')
        aoi_rows = ';'.join(str(r['source_row']) for r in prefix)
        b['aoi'] = float(np.clip(.94 + .002*(np.mean([r['values'][2] for r in prefix])-reference[2]) - .04*b['paste'] + recipe_rng.normal(0, .045), .45, 1))
        for j in range(protocol['units_per_virtual_batch']):
            uid = f'SIM73-U{len(units)+1:06d}'
            rng = np.random.default_rng(np.random.SeedSequence([protocol['seed'], bi, j, 2]))
            erng = np.random.default_rng(np.random.SeedSequence([protocol['seed'], bi, j, 3]))
            entry = p['entry_offset_seconds'] + j*p['board_pitch_mm']/(p['speed_cm_min']*10/60)
            feedback, lineage, exit_offset = aligned_feedback(window, entry, protocol)
            actual, features, latent = propose(rng, b, feedback, reference, g, protocol)
            first_round = g.make_round(rng)
            first = g.evaluate(actual, first_round)
            if mfg_features is None:
                mfg_features = list(features)
            row = dict(sample_id=uid, batch_id=bid, split=split, provenance='设备反馈约束的半合成电表履历',
                       enterprise_measured=0, y_any_fail=first['any_fail'],
                       y_metering_fail=first['metering_fail'], y_communication_fail=first['communication_fail'],
                       y_display_fail=first['display_fail'], **features,
                       **dict(zip(g.OBS, first['obs'].tolist())),
                       lcd_missing_positions=';'.join(f'D{s//7+1}-{chr(97+s%7)}' for s in first['missing']))
            if first['any_fail']:
                conf, checks, interventions, repeats = evidence(uid, bid, split, actual, first, features, erng, g)
                confirmations.append(conf)
                diagnostics.extend(checks)
                repairs.extend(interventions)
                retests.extend(repeats)
                row.update({k: conf[k] for k in ['confirmation_status', 'confirmed_cause_code', 'eligible_single_cause_label']})
            else:
                row.update(confirmation_status='不适用：首次通过', confirmed_cause_code=None, eligible_single_cause_label=0)
            units.append(row)
            latents.append(dict(sample_id=uid, **latent, truth_only=1))
            # Audit-only ideal interventions. They do not select or label a unit.
            counter = []
            for k in range(8):
                factors = np.ones(8)
                factors[k] = 0
                counter.append(g.evaluate(actual, first_round, factors)['any_fail'])
            oracle.append(dict(sample_id=uid, oracle_single_sufficient_codes=';'.join(g.CODES[k] for k, value in enumerate(counter) if first['any_fail'] and not value), truth_only=1))
            source_map.append(dict(sample_id=uid, batch_id=bid, source_window_id=window['window_id'],
                                   aoi_prefix_point3_rows=aoi_rows,
                                   source_date=window['date'], split=split,
                                   source_background_meter=b['source_meter'], source_ct=b['source_ct'],
                                   source_crystal=b['source_crystal'],
                                   scenario_entry_at=(start+pd.Timedelta(seconds=entry)).isoformat(),
                                   scenario_exit_at=(start+pd.Timedelta(seconds=exit_offset)).isoformat(),
                                   snapshot_at=(start+pd.Timedelta(seconds=exit_offset+p['snapshot_delay_after_exit_seconds'])).isoformat(),
                                   initial_test_at=(start+pd.Timedelta(seconds=exit_offset+p['first_test_delay_after_exit_seconds'])).isoformat(),
                                   first_readable_delay_seconds=p['logging_delay_seconds'],
                                   simulated_link=True, product_link_measured=False,
                                   source_xlsx_sha256=feedback_manifest['source_sha256'],
                                   lineage=json.dumps(lineage, ensure_ascii=False, separators=(',', ':'))))
            frames.append(dict(sample_id=uid, frame_losses_hex=np.packbits(first['frames']).tobytes().hex()))
        if (bi+1) % 50 == 0:
            print(f'Continuous histories {len(units)} / {sum(protocol["virtual_batches"].values())*protocol["units_per_virtual_batch"]}', flush=True)
    tables = {'production.csv': units, 'source_mapping.csv': source_map, 'latent_audit_only.csv': latents,
              'confirmation.csv': confirmations, 'diagnostic_checks.csv': diagnostics, 'repair.csv': repairs,
              'retests.csv': retests, 'oracle_audit_only.csv': oracle, 'frames_audit_only.csv': frames}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output / name, index=False, encoding='utf-8-sig')
    contract = dict(version=protocol['version'], manufacturing_features=mfg_features,
                    diagnosis_observations=g.OBS,
                    causes=g.CODES, error_limits_pct=g.C['error_limits_pct'], comm_trials=g.C['comm_trials'],
                    source_scope=protocol['source_kind'], oracle_training_allowed=False,
                    diagnosis_label='confirmed_cause_code', diagnosis_filter='eligible_single_cause_label == 1',
                    risk_input_scope='manufacturing_features only',
                    diagnosis_input_scope='manufacturing_features + diagnosis_observations',
                    model_input_whitelist={'preinspection_risk': mfg_features,
                                           'posttest_diagnosis_common_budget': mfg_features + g.OBS},
                    model_input_exclusions=['sample_id', 'batch_id', 'split', 'provenance', 'enterprise_measured',
                                            'source_mapping', 'source_window_id', 'source_date', 'lineage',
                                            'lcd_missing_positions', 'confirmation_status', 'confirmed_cause_code',
                                            'eligible_single_cause_label', 'y_any_fail', 'y_metering_fail',
                                            'y_communication_fail', 'y_display_fail', 'diagnostic_checks', 'repair',
                                            'retests', 'latent_audit_only', 'oracle_audit_only',
                                            'frames_audit_only', 'frame_losses_hex'],
                    supervision_only={'preinspection_risk': ['y_metering_fail', 'y_communication_fail', 'y_display_fail'],
                                      'posttest_diagnosis': ['confirmed_cause_code', 'eligible_single_cause_label']},
                    forbidden_inputs=['sample_id', 'batch_id', 'split', 'provenance', 'source_mapping', 'lcd_missing_positions',
                                      'confirmation_status', 'confirmed_cause_code', 'eligible_single_cause_label',
                                      'y_any_fail', 'y_metering_fail', 'y_communication_fail', 'y_display_fail',
                                      'enterprise_measured', 'latent_audit_only', 'oracle_audit_only',
                                      'diagnostic_checks', 'repair', 'retests', 'frames_audit_only', 'frame_losses_hex'],
                    feature_granularity='Four feedback references are source observations under a simulated linkage. CT readings, cleanliness, AOI, incoming margins, local states and product labels remain simulated or source-derived proxies.',
                    legacy_weight_compatible=False)
    write_json(output / 'model_contract.json', contract)
    d = pd.DataFrame(units)
    summary = dict(version=protocol['version'], units=len(units), virtual_batches=len(selected),
                   proposals=len(units), outcome_rejections=0, root_cause_rejections=0, repair_outcome_rejections=0,
                   normal=int((d.y_any_fail == 0).sum()), failed=int(d.y_any_fail.sum()),
                   simulated_failure_fraction=float(d.y_any_fail.mean()), real_factory_yield_estimate=False,
                   eligible_single_cause_labels=int(d.eligible_single_cause_label.sum()),
                   evidence_counts=d.confirmation_status.value_counts().to_dict(),
                   split_counts=d.groupby('split').y_any_fail.agg(['size', 'sum']).reset_index().to_dict('records'),
                   eligible_class_counts=d[d.eligible_single_cause_label.eq(1)].groupby(['split', 'confirmed_cause_code']).size().rename('n').reset_index().to_dict('records'),
                   manufacturing_dimensions=len(mfg_features), observation_dimensions=len(g.OBS),
                   optional_assay_dimensions=0, performance_target=None)
    write_json(output / 'summary.json', summary)
    write_json(output / 'data_hashes.json', {p.name: sha256(p) for p in sorted(output.glob('*.csv'))})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--layout-source', type=Path, required=True)
    parser.add_argument('--legacy-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=HERE/'protocol.json')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    generate(args.source, args.layout_source, args.legacy_root, args.output, args.protocol, args.smoke)
