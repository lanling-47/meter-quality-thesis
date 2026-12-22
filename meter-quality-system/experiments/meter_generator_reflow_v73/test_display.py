"""Mechanism-level invariants for the hypothetical LCD forward process.

These tests exercise equations and interventions with synthetic parameters.
They do not set target class counts or model predictions.
"""
import json
from pathlib import Path
import unittest

import numpy as np

from display import assemble, illuminate


class TestDisplayMechanism(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(
            Path(__file__).with_name("protocol.json").read_text(encoding="utf8")
        )["display"]
        self.batch = {"offset": 0.012, "lcd_lot_margin": 0.68}
        self.rd = {"activation": np.array([0.5] * 8), "seg": np.linspace(0.0, 1.0, 42)}
        self.act = np.ones(8)
        self.d = np.zeros(8)

    def make_unit(self, seed=5, cfg=None, line_draw=0.2):
        return assemble(
            self.batch,
            line_draw=line_draw,
            compression=0.8,
            fit_error=0.5,
            part_error=0.0,
            channel_rng=np.random.default_rng(seed),
            cfg=cfg or self.cfg,
        )

    def fails(self, unit, d=None, cfg=None):
        return illuminate(unit[2], self.rd, np.zeros(8) if d is None else d, self.act,
                          cfg or self.cfg)

    def test_contact_pattern_is_one_full_equivalent_line(self):
        for ncom in (6, 3):
            cfg = dict(self.cfg, logical_com=ncom)
            nseg = 42 // ncom
            for draw in (0.0, 0.4, 0.999999):
                unit = self.make_unit(cfg=cfg, line_draw=draw)
                mask = unit[2]["lcd_pattern"].reshape(ncom, nseg)
                self.assertEqual(int(mask.sum()), nseg if draw * (ncom + nseg) < ncom else ncom)
                row_affected = int((mask.sum(axis=1) > 0).sum())
                col_affected = int((mask.sum(axis=0) > 0).sum())
                self.assertTrue((row_affected == 1 and col_affected == nseg) or
                                (row_affected == ncom and col_affected == 1))

    def test_display_mechanisms_are_monotone_under_shared_randomness(self):
        unit = self.make_unit(seed=7, line_draw=0.03)
        baseline = set(self.fails(unit))
        for cause in (4, 5, 7):
            mild = np.zeros(8)
            strong = np.zeros(8)
            mild[cause] = 0.35
            strong[cause] = 0.8
            mild_fails = set(self.fails(unit, mild))
            strong_fails = set(self.fails(unit, strong))
            self.assertTrue(baseline.issubset(mild_fails))
            self.assertTrue(mild_fails.issubset(strong_fails))

    def test_shared_threshold_orders_missing_segments(self):
        unit = self.make_unit(seed=13, line_draw=0.0)
        low = dict(self.cfg, threshold=0.40)
        high = dict(self.cfg, threshold=0.46)
        self.assertTrue(set(self.fails(unit, cfg=low)).issubset(set(self.fails(unit, cfg=high))))

    def test_retest_keeps_product_offsets_fixed(self):
        unit = self.make_unit(seed=19, line_draw=0.82)
        first = self.fails(unit)
        second = self.fails(unit)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(unit[2]["lcd_pattern"], self.make_unit(seed=19, line_draw=0.82)[2]["lcd_pattern"])
        np.testing.assert_array_equal(unit[2]["lcd_offset"], self.make_unit(seed=19, line_draw=0.82)[2]["lcd_offset"])

    def test_supply_contact_and_driver_are_distinct_channels(self):
        unit = self.make_unit(seed=23, line_draw=0.01)
        baseline = set(self.fails(unit))
        contact = np.zeros(8); contact[4] = 1.0
        driver = np.zeros(8); driver[7] = 1.0
        supply = np.zeros(8); supply[5] = 1.0
        contact_fail = set(self.fails(unit, contact))
        driver_fail = set(self.fails(unit, driver))
        supply_fail = set(self.fails(unit, supply))
        # The chosen line draw selects one COM row. A contact defect is local,
        # the driver defect acts globally, and weak supply remains cell-level.
        self.assertEqual(len(contact_fail - baseline), 7)
        self.assertEqual(len(driver_fail - baseline), 42)
        self.assertEqual(len(supply_fail - baseline), 1)
        self.assertTrue(contact_fail.issubset(driver_fail))
        self.assertNotEqual(contact_fail, supply_fail)


if __name__ == "__main__":
    unittest.main()
