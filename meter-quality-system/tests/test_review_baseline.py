"""Numeric export checks, independent of the native LightGBM library."""
import json
import math
from pathlib import Path

import pytest

from remf_app.review_baseline import ReviewBaseline


def example(tmp_path):
    tree = dict(feature=[0, -1, -1], threshold=[0.5, 0, 0], left=[1, 0, 0],
                right=[2, 0, 0], value=[0, 2, -1])
    constant = dict(feature=[-1], threshold=[0], left=[0], right=[0], value=[0])
    cfg = dict(observations=['a'], causes=['x', 'y'], temperature=1,
               full_name='review', version='test', scope='test',
               models=[dict(trees=[tree, constant])])
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    return path


def test_exact_threshold_and_independent_output(tmp_path):
    model = ReviewBaseline(example(tmp_path), ['a'], ['x', 'y'])
    a = model.predict_values([0.5])
    b = model.predict_values([0.50001])
    assert a['independent_ranking'] is True
    assert a['probabilities'][0] == pytest.approx(1 / (1 + math.exp(-2)))
    assert b['probabilities'][0] == pytest.approx(1 / (1 + math.exp(1)))


@pytest.mark.parametrize('values', [[], [float('nan')], [float('inf')], [0, 1]])
def test_reject_invalid_observations(tmp_path, values):
    model = ReviewBaseline(example(tmp_path), ['a'], ['x', 'y'])
    with pytest.raises(ValueError):
        model.predict_values(values)


def test_contract_order_checked(tmp_path):
    path = example(tmp_path)
    with pytest.raises(ValueError):
        ReviewBaseline(path, ['b'], ['x', 'y'])
    with pytest.raises(ValueError):
        ReviewBaseline(path, ['a'], ['y', 'x'])


def test_cycles_rejected(tmp_path):
    path = example(tmp_path)
    cfg = json.loads(path.read_text(encoding='utf-8'))
    cfg['models'][0]['trees'][0]['left'][0] = 0
    path.write_text(json.dumps(cfg), encoding='utf-8')
    with pytest.raises(ValueError):
        ReviewBaseline(path, ['a'], ['x', 'y'])
