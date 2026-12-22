"""Reconcile the frozen GPU pilot with original repair rows. No fitting/tuning."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'bosch_physics_design'
SOURCE = ROOT.parent / '.codex_analysis/GBH2-24_20260930_105717/GBH2-24'


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['说明'])
        w.writeheader()
        w.writerows(rows)


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    OUT.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this audit; no CPU fallback')
    spec = importlib.util.spec_from_file_location('gpu_pilot', ROOT / 'run_bosch_multimodal_gpu.py')
    gpu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu)
    events, mes = gpu.load_adapter().events_from_mes(gpu.MES)
    groups = gpu.split_events(events)
    arrays, metadata = gpu.build_arrays(groups)
    split_by_serial = {e['serial']: s for s, g in zip(['train', 'validation', 'test'], groups) for e in g}
    event_by_serial = {e['serial']: e for e in events}
    hash_to_serial = {gpu.device_hash(s): s for s in mes['serials']}
    first_mes = {}
    for e in mes['events'].values():
        if e['date'] and (e['serial'] not in first_mes or e['date'] < first_mes[e['serial']]['date']):
            first_mes[e['serial']] = e

    pred_path = ROOT / 'bosch_multimodal_gpu/test_predictions_and_anomalies.csv'
    pred_rows = list(csv.DictReader(pred_path.open(encoding='utf-8-sig', newline='')))
    frozen = {hash_to_serial[r['device_id_sha256_24']]: r for r in pred_rows}
    assert len(frozen) == 2187 and set(frozen) == {e['serial'] for e in groups[2]}
    candidates = {s for s, r in frozen.items() if r['priority_review'].lower() == 'true'}

    # Reload every checkpoint and compare predictions, without overwriting the pilot.
    predictions, checkpoint_rows = {}, []
    for mode in ['numeric_mlp', 'concat', 'gated']:
        seeds = gpu.SEEDS if mode == 'gated' else [gpu.SEEDS[0]]
        for seed in seeds:
            path = ROOT / f'bosch_multimodal_gpu/{mode}_seed{seed}.pt'
            model = gpu.MultimodalResidualNet(len(metadata['type_vocab']), len(metadata['model_vocab']), mode).cuda()
            model.load_state_dict(torch.load(path, map_location='cuda'))
            model.eval()
            per_split = {s: gpu.evaluate(model, arrays[s])[0] for s in ['train', 'validation', 'test']}
            predictions[(mode, seed)] = per_split
            checkpoint_rows.append({'mode': mode, 'seed': seed, 'sha256': file_hash(path),
                                    'test_mae_A': float(np.mean(np.abs(per_split['test'] - arrays['test']['target'].ravel())))})
    gated_by_split = {s: np.mean([predictions[('gated', seed)][s] for seed in gpu.SEEDS], axis=0)
                      for s in ['train', 'validation', 'test']}
    reload_map = {e['serial']: float(p) for e, p in zip(groups[2], gated_by_split['test'])}
    max_diff = max(abs(reload_map[s] - float(r['prediction_gated_ensemble_A'])) for s, r in frozen.items())
    checkpoint_match = max_diff < 1e-6
    # Always retain the published CSV scores for the fixed-candidate correspondence.

    book = load_workbook(SOURCE / 'GBH2-24 2026.08 维修记录.xlsx', read_only=True, data_only=True)
    sheet = book['所有生产日期']
    repair_rows, repairs = [], defaultdict(list)
    for row_no, row in enumerate(sheet.iter_rows(min_row=2, max_col=13, values_only=True), 2):
        if row[0] == 'Overall Result' or row[4] in (None, ''):
            continue
        serial = str(row[4]).strip()
        rec = {'维修原表行号': row_no, '序列号': serial,
               '维修产品码': str(row[0] or ''), '维修型号原文': str(row[1] or ''),
               '国家': str(row[2] or ''), '维修备件料号': str(row[5] or ''),
               '维修部件原文': str(row[6] or ''), '动作原文': str(row[7] or ''),
               '制造月份原文': str(row[8] or ''), '购买月份原文': str(row[9] or ''),
               '到站月份原文': str(row[10] or ''), '维修订单': str(row[11] or ''),
               '案例计数原文': str(row[12] or '')}
        repair_rows.append(rec)
        repairs[serial].append(rec)
    book.close()

    intersection = set(mes['serials']) & set(repairs)
    matched, matched_details = [], []
    for serial in sorted(intersection):
        e = first_mes[serial]
        rr = repairs[serial]
        month = e['date'].strftime('%m.%Y')
        month_ok = all(r['制造月份原文'] == month for r in rr)
        p = frozen.get(serial)
        parts = sorted({r['维修部件原文'] for r in rr})
        rec = {'序列号': serial, '设备匿名ID': gpu.device_hash(serial),
               'MES日期': str(e['date'].date()), 'MES产品码': e['type'], 'MES型号': e['tool'],
               '数据分组': split_by_serial.get(serial, 'excluded'),
               '维修型号原文': '；'.join(sorted({r['维修型号原文'] for r in rr})),
               '维修制造月份': '；'.join(sorted({r['制造月份原文'] for r in rr})),
               '制造月份核对': '表面一致' if month_ok else '冲突待核',
               '型号映射状态': '尚无企业正式映射',
               '维修记录行数': len(rr), '维修部件': '；'.join(parts),
               '维修原表行号': ','.join(str(r['维修原表行号']) for r in rr),
               '原GPU测试候选': ('是' if serial in candidates else '否') if p else '不在测试集',
               '候选排序': int(p['rank_by_robust_residual']) if p else None,
               '异常分数': float(p['robust_residual_score']) if p else None,
               'WP3实测_A': float(p['target_WP3_current_A']) if p else None,
               'WP3预测_A': float(p['prediction_gated_ensemble_A']) if p else None,
               'WP3有符号残差_A': float(p['signed_residual_A']) if p else None,
               '证据状态': '序列字符串匹配；维修部件不等于确诊根因'}
        matched.append(rec)
        for r in rr:
            matched_details.append({**r, '数据分组': rec['数据分组'], 'MES日期': rec['MES日期'],
                                    'MES型号': e['tool'], '制造月份核对': rec['制造月份核对'],
                                    '原GPU测试候选': rec['原GPU测试候选']})

    candidate_rows = []
    for serial in sorted(candidates, key=lambda s: int(frozen[s]['rank_by_robust_residual'])):
        r = frozen[serial]
        candidate_rows.append({'序列号': serial, '设备匿名ID': r['device_id_sha256_24'],
                               '生产检测日期': r['production_date'], 'MES型号': r['product_model'],
                               '候选排序': int(r['rank_by_robust_residual']),
                               '异常分数': float(r['robust_residual_score']),
                               'WP3实测_A': float(r['target_WP3_current_A']),
                               'WP3预测_A': float(r['prediction_gated_ensemble_A']),
                               '有符号残差_A': float(r['signed_residual_A']),
                               '维修记录行数': len(repairs.get(serial, [])),
                               '维修部件': '；'.join(sorted({x['维修部件原文'] for x in repairs.get(serial, [])})),
                               '维修关联状态': '有字符串交集待核身份' if serial in repairs else '当前维修表未匹配；健康状态未知'})

    # Auditable per-field observations; do not infer physical quantities from labels.
    field_stats = []
    for name, p in mes['parameter'].items():
        v = np.asarray([e['values'][name] for e in events if e['values'].get(name) is not None])
        field_stats.append({'参数': name, '原单位': ';'.join(p['units']), '有效首检数': len(v),
                            '零值数': int(np.sum(v == 0)), '首检中位数': float(np.median(v)),
                            '首检P05': float(np.quantile(v, .05)), '首检P95': float(np.quantile(v, .95)),
                            '原状态分布': json.dumps(p['states'], ensure_ascii=False)})

    write_csv('异常候选设备.csv', candidate_rows)
    write_csv('MES维修交集逐台核对.csv', matched)
    write_csv('维修原行证据.csv', matched_details)
    write_csv('检测字段审计.csv', field_stats)
    test_matches = [r for r in matched if r['数据分组'] == 'test']
    tests = {r['序列号'] for r in test_matches}
    coherent = {r['序列号'] for r in test_matches if r['制造月份核对'] == '表面一致'}
    # Distribution, not fault-class accuracy; unmatched products have unknown status.
    stats = {
        'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'mes_devices': len(mes['serials']), 'eligible_devices': len(events),
        'repair_rows': len(repair_rows), 'repair_unique_serials': len(repairs),
        'all_exact_string_overlap': len(intersection),
        'month_coherent_overlap': sum(r['制造月份核对'] == '表面一致' for r in matched),
        'month_conflicting_overlap': sum(r['制造月份核对'] != '表面一致' for r in matched),
        'overlap_by_split': dict(Counter(r['数据分组'] for r in matched)),
        'test_devices': len(frozen), 'test_candidates': len(candidates),
        'candidate_threshold': json.loads((ROOT / 'bosch_multimodal_gpu/summary.json').read_text(encoding='utf-8'))['anomaly_threshold'],
        'test_repair_string_overlap': len(tests), 'test_month_coherent_repair_overlap': len(coherent),
        'candidates_with_repair_string_overlap': len(candidates & tests),
        'candidates_with_month_coherent_overlap': len(candidates & coherent),
        'test_repair_rank': sorted(int(frozen[s]['rank_by_robust_residual']) for s in tests),
        'test_repair_parts': dict(Counter(r['维修部件原文'] for r in matched_details if r['数据分组'] == 'test')),
        'checkpoint_reload_max_abs_diff_A': max_diff, 'checkpoint_csv_agree_1e_6': checkpoint_match,
        'checkpoint_details': checkpoint_rows,
        'sources_sha256': {p.name: file_hash(p) for p in [gpu.MES, SOURCE / 'GBH2-24 2026.08 维修记录.xlsx', pred_path]},
        'limits': ['No verified healthy negatives', 'Exact string match is not confirmed identity',
                   'Repair parts are not confirmed fault causes', 'No threshold adjustment using repair overlap']}
    (OUT / 'audit_summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'workbook_data.json').write_text(json.dumps({'summary': stats, 'candidates': candidate_rows,
                     'matched': matched, 'repair_details': matched_details, 'fields': field_stats},
                     ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in stats.items() if k not in ['checkpoint_details', 'sources_sha256']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
