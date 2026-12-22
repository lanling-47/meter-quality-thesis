"""Reproducible semi-synthetic meter dataset. No clock/timekeeping output is read or generated."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent
FILES = {
    'aging': '单相表-20版正面布局的耐久性（可靠性）试验数据26.3.6.xlsx',
    'component': '晶振和互感器10个样品的检验数据26.3.11.xlsx',
    'process': '样品出厂检测和数字化电路板生产过程数据26.xlsx',
}
CONDITIONS = ['Imin_1.0', 'Imin_0.5L', 'Itr_1.0', 'Itr_0.5L', '10Itr_1.0', '10Itr_0.5L', 'Imax_half_1.0', 'Imax_half_0.5L', 'Imax_1.0', 'Imax_0.5L']
ANCHORS = ['5%', '20%', '100%', '100%20A', '210%20A', 'Imax60%']
CHAINS = [
    ('CT_RESIDUAL', '互感器多点偏差与增益/相位补偿不匹配', '互感器及采样通道', '增益与相位残差', '电流及功率因数相关计量偏差', '计量超差'),
    ('SAMPLING_SOLDER', '回流设备温度及速度偏离配方', '采样连接点', '润湿或接触裕量下降', '采样增益衰减', '计量超差'),
    ('PCB_RESIDUE', '焊后清洁控制不足的模拟代理', '高阻采样节点', '残留吸湿及寄生泄漏', '小电流相对偏置放大', '小电流计量超差'),
    ('RS485_JOINT', '焊接偏差及连接裕量不足', '假设为回流装配的RS485接口连接', '连接稳定性下降', '报文收发失败增加', '通信异常'),
    ('LCD_CONTACT', '贴装位置偏移及连接裕量不足', 'LCD SEG/COM连接', '连接不可靠', '部分段不能点亮', '显示缺段'),
]


def jd(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def dump(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save(p, rows):
    with Path(p).open('w', encoding='utf-8-sig', newline='') as h:
        wr = csv.DictWriter(h, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_sources(raw):
    # Bounded reads: aging files contain oversized formatting on unrelated sheets.
    ws = {k: openpyxl.load_workbook(raw / n, data_only=True, read_only=True) for k, n in FILES.items()}
    grid = list(ws['aging']['基本误差'].iter_rows(min_row=1, max_row=12, max_col=32, values_only=True))
    groups, refs = [], []
    for t in range(1):
        groups.append({str(grid[1 + 11*t][c]): [float(grid[2 + 11*t+j][c]) for j in range(10)] for c in range(2, 32)})
        refs.append({str(grid[1 + 11*t][c]): [f'{openpyxl.utils.get_column_letter(c+1)}{3+11*t+j}' for j in range(10)] for c in range(2, 32)})
    ids = sorted(set.intersection(*(set(g) for g in groups)), key=int)
    trajectories = {i: np.array([g[i] for g in groups]) for i in ids}
    s = ws['component']['互感器测试数据']
    cg = list(s.iter_rows(min_row=1, max_row=37, max_col=32, values_only=True))
    ac = np.empty((10, 2, 6, 2))
    records = []
    for j in range(10):
        for direction in range(3):
            row = 8 + 3*j + direction
            for k, label in enumerate(ANCHORS):
                ratio = float(cg[row-1][20+2*k]); phase = float(cg[row-1][21+2*k])
                if direction < 2:
                    ac[j, direction, k] = [ratio, phase]
                records.append(dict(source_sample=j+1, component='互感器', test_regime='交流升降流', direction=['升', '降', '原表变差'][direction], anchor=label,
                                    current_fraction_100pct=[.05, .2, 1, None, None, None][k], current_A=None,
                                    ratio_pct=ratio, phase_arcmin=phase, crystal_ppm=None,
                                    source_file=FILES['component'], source_sheet='互感器测试数据', source_cells=f'{openpyxl.utils.get_column_letter(21+2*k)}{row}:{openpyxl.utils.get_column_letter(22+2*k)}{row}',
                                    usage='前3点升/降流参与计量，其余保留来源与核对'))
        for k, amps in enumerate([.5, 2.5, 5, 10, 28, 42, 60, 72]):
            row = 8+j
            records.append(dict(source_sample=j+1, component='互感器', test_regime='抗直流', direction='原表', anchor=f'{amps}A', current_fraction_100pct=None, current_A=amps,
                                ratio_pct=float(cg[row-1][1+2*k]), phase_arcmin=float(cg[row-1][2+2*k]), crystal_ppm=None,
                                source_file=FILES['component'], source_sheet='互感器测试数据', source_cells=f'{openpyxl.utils.get_column_letter(2+2*k)}{row}:{openpyxl.utils.get_column_letter(3+2*k)}{row}',
                                usage='独立原始记录，不输入普通交流计量响应'))
    sx = list(ws['component']['晶振测试数据'].iter_rows(min_row=1, max_row=12, max_col=6, values_only=True))
    crystal = [float(sx[2+j][5]) for j in range(10)]
    for j, ppm in enumerate(crystal):
        records.append(dict(source_sample=j+1, component='晶振', test_regime='来料频差', direction=None, anchor=None, current_fraction_100pct=None, current_A=None,
                            ratio_pct=None, phase_arcmin=None, crystal_ppm=ppm, source_file=FILES['component'], source_sheet='晶振测试数据', source_cells=f'F{3+j}', usage='元件背景及模拟装配元数据，不参与标签和模型输入'))
    pg = list(ws['process']['确认版'].iter_rows(min_row=1, max_row=85, max_col=4, values_only=True))
    z = np.array([float(str(pg[r-1][0]).replace('℃', '')) for r in range(55, 65)])
    metadata = dict(ct_model=str(cg[0][0]).replace('互感器型号：', ''), ct_source_lot='20251220',
                    crystal_model=str(sx[2][0]), crystal_source_lot=str(sx[2][1]), crystal_load_capacitance_pF=float(sx[2][3]),
                    crystal_frequency_original=str(sx[2][2]), crystal_frequency_Hz=None, frequency_status='原Hz表头与3.5795数值待企业确认',
                    wave_preheat_C=[130, 140, 150], wave_solder_C=300, wave_flux_raw='0.2', wave_heights_raw='38.0/38.6', wave_units_status='喷涂量与波峰高度单位未确认')
    for w in ws.values():
        w.close()
    manifest = [dict(key=k, file=n, sha256=digest(raw/n), used_sheets={'aging':['基本误差'], 'component':['互感器测试数据','晶振测试数据'], 'process':['确认版']}[k]) for k, n in FILES.items()]
    return ids, trajectories, refs, ac, crystal, z, records, metadata, manifest

