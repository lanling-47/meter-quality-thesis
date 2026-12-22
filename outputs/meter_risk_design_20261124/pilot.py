"""Paired simulator sampling audit. Run with sklearn 1.5 and the V6 source files."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / 'meter_samples_v6_20261116'
sys.path.insert(0, str(SRC))
import generate_v6 as sim

EVENTS = ['any_fail', 'metering_fail', 'communication_fail', 'display_fail']
SOURCES = json.loads((SRC / 'source_split_reference.json').read_text())
SPLITS = [('train', 320, range(6)), ('validation', 90, range(6, 8)), ('test', 90, range(8, 10))]


def features(f, ref):
    # Engineering quantities available before the first test, common to both arms.
    residuals = []
    for direction in ['up', 'down']:
        for current in ['005', '020', '100']:
            ratio = f[f'ct_{direction}_{current}_ratio_sim_pct'] - f['reference_ct_ratio_pct'] + f['gain_compensation_increment_sim_pct']
            phase = f[f'ct_{direction}_{current}_phase_sim_arcmin'] - f['reference_ct_phase_arcmin'] + f['phase_compensation_increment_sim_arcmin']
            residuals.extend([abs(ratio), abs(ratio - np.sqrt(3) * 100 * np.deg2rad(phase / 60))])
    temp = np.mean([f[f'reflow_zone_{k:02}_reading_sim_C'] for k in [8, 9, 10]]) - ref
    cols = ['conveyor_reading_sim_cm_min', 'aoi_wetting_fraction_sim', 'cleaning_ionic_measurement_sim_ug_cm2',
            'solder_paste_lot_activity_proxy', 'power_incoming_lot_margin_proxy',
            'rs485_incoming_lot_margin_proxy', 'lcd_incoming_lot_margin_proxy']
    return [max(residuals), np.mean(residuals), temp, abs(f['placement_offset_sim_mm'])] + [f[c] for c in cols]


def generate():
    sim.init_sources()
    ref = sim.SOURCE[5][7:].mean()
    rows = []
    for s, (split, batches, cts) in enumerate(SPLITS):
        meters = sorted([m for m, grp in SOURCES.items() if grp == split], key=int)
        qrng = np.random.default_rng([20261124, s])
        targets = qrng.permutation(np.arange(20 * batches) % 10 == 0)
        for b in range(batches):
            recipe = sim.batch_recipe(qrng, b, split, meters[b % len(meters)], cts[b % len(cts)], cts[(b + 1) % len(cts)])
            for u in range(20):
                rng = np.random.default_rng([11957, s, b, u])
                for attempt in range(10001):
                    a, f, _ = sim.propose(rng, recipe)
                    y = sim.evaluate(a, sim.make_round(rng))
                    keep = y['any_fail'] == targets[b * 20 + u]
                    if attempt == 0 or keep:
                        record = [split, b, *[y[k] for k in EVENTS], *features(f, ref)]
                        if attempt == 0:
                            rows.append(['consecutive', *record])
                        if keep:
                            rows.append(['quota', *record])
                            break
                else:
                    raise RuntimeError('quota exhausted')
    return pd.DataFrame(rows, columns=['arm', 'split', 'batch', *EVENTS, *range(11)])


def score(df):
    results = []
    bins = []
    for arm, data in df.groupby('arm'):
        train, cal, test = [data[data.split == s] for s, _, _ in SPLITS]
        for event in EVENTS:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000))
            model.fit(train[list(range(11))], train[event])
            # Independent validation batches fit a single intercept and slope.
            logits = model.decision_function(cal[list(range(11))])
            scale = LogisticRegression(C=1.).fit(logits[:, None], cal[event])
            p = scale.predict_proba(model.decision_function(test[list(range(11))])[:, None])[:, 1]
            y = test[event].to_numpy()
            base = cal[event].mean()
            gain = (y - base) ** 2 - (y - p) ** 2
            batch_gain = pd.Series(gain).groupby(test.batch.to_numpy()).mean().to_numpy()
            boot = np.random.default_rng(811).choice(batch_gain, (3000, len(batch_gain))).mean(axis=1)
            ci = np.quantile(boot, [.025, .975])
            results.append(dict(arm=arm, event=event, n=len(y), cases=int(y.sum()), baseline=base,
                                predicted=p.mean(), auc=roc_auc_score(y, p), brier=np.mean((y-p)**2),
                                brier_gain=gain.mean(), low=ci[0], high=ci[1], slope=scale.coef_[0, 0]))
            for i, ix in enumerate(np.array_split(np.argsort(p), 5)):
                bins.append(dict(arm=arm,event=event,quintile=i+1,n=len(ix),cases=int(y[ix].sum()),predicted=p[ix].mean(),observed=y[ix].mean()))
    pd.DataFrame(results).to_csv(OUT / 'pilot_metrics.csv', index=False)
    pd.DataFrame(bins).to_csv(OUT / 'pilot_quintiles.csv', index=False)


if __name__ == '__main__':
    score(generate())
