"""Metric math, presence classification, and verdict promotion."""
from __future__ import annotations

import unittest

import numpy as np

from common import load_tool

M = load_tool()


def _dims(**kw):
    base = dict(deck_nx=6, deck_ny=5, deck_nz=4, dx=2.0, dy=2.0)
    base.update(kw)
    return M.DimsContext(**base)


class TestFieldMetrics(unittest.TestCase):
    def test_known_values(self):
        a = np.array([1.0, 2.0, 3.0], dtype="<f4")
        b = np.array([1.0, 2.0, 6.0], dtype="<f4")
        m = M.compute_field(a, b, 10, "x")
        self.assertEqual(m.sum_a, 6.0)
        self.assertEqual(m.sum_b, 9.0)
        self.assertAlmostEqual(m.rel_diff, 3.0 / 9.0)
        self.assertAlmostEqual(m.rmse, np.sqrt(9.0 / 3.0))
        self.assertEqual(m.max_abs_diff, 3.0)
        self.assertEqual(m.n_diff_cells, 1)
        self.assertFalse(m.byte_equal)

    def test_equal_is_byte_equal(self):
        a = np.arange(5, dtype="<f4")
        m = M.compute_field(a, a.copy(), 0)
        self.assertTrue(m.byte_equal)
        self.assertEqual((m.rel_diff, m.rmse, m.max_abs_diff), (0.0, 0.0, 0.0))

    def test_int_field(self):
        a = np.array([1, 2, 3], dtype="<i4")
        b = np.array([1, 5, 3], dtype="<i4")
        m = M.compute_int_field(a, b, 0)
        self.assertEqual((m.n_diff_cells, m.max_abs_diff), (1, 3))


class TestEvaluateMissing(unittest.TestCase):
    def setUp(self):
        self.spec = M.PRODUCTS["fuels_moist"]          # flag 8 gated
        self.on = _dims(flags13=(1,) * 13)
        self.off = _dims(flags13=(1,) * 7 + (0,) + (1,) * 5)

    def _st(self, sa, sb, da=None, db=None, spec=None):
        return M.evaluate_missing(spec or self.spec, sa, sb,
                                  da or self.on, db or self.on)[0]

    def test_matrix(self):
        self.assertEqual(self._st([0, 10], [0, 10]), "ok")
        self.assertEqual(self._st([], []), "missing")                    # expected, none
        self.assertEqual(self._st([], [], self.off, self.off), "absent")  # flag off
        self.assertEqual(self._st([0, 10], []), "missing_b")
        self.assertEqual(self._st([], [0, 10]), "missing_a")
        self.assertEqual(self._st([0, 10], [0]), "partial")              # crashed-run
        self.assertEqual(self._st([0, 10], [], self.on, self.off), "extra_a")

    def test_t0_only_blessing(self):
        spec = M.PRODUCTS["fuels_dens"]                # flag3_or_t0
        off3 = _dims(flags13=(1, 1, 0) + (1,) * 8 + (1, 1))
        st = M.evaluate_missing(spec, [0], [0, 10, 20], off3, self.on)[0]
        self.assertEqual(st, "t0_only")
        st = M.evaluate_missing(spec, [0, 10], [0, 10, 20], off3, self.on)[0]
        self.assertEqual(st, "partial")                # not just t0 → suspicious

    def test_unknown_flags_presence_based(self):
        d = _dims()                                    # no QUIC_fire.inp parsed
        self.assertEqual(self._st([], [], d, d), "absent")
        self.assertEqual(self._st([0], [0], d, d), "ok")


class TestMissingVerdicts(unittest.TestCase):
    def test_gate_product_follows_policy(self):
        spec = M.PRODUCTS["fuels_dens"]
        pol = M.ProductPolicy(role="gate")
        self.assertEqual(M.missing_verdict_for("missing_b", spec, pol, "fail"), M.FAIL)
        self.assertEqual(M.missing_verdict_for("missing_b", spec, pol, "warn"), M.WARN)
        self.assertEqual(M.missing_verdict_for("missing_b", spec, pol, "ignore"), M.SKIP)
        self.assertEqual(M.missing_verdict_for("ok", spec, pol, "fail"), M.SKIP)
        self.assertEqual(M.missing_verdict_for("t0_only", spec, pol, "fail"), M.SKIP)

    def test_info_product_caps_at_warn(self):
        spec = M.PRODUCTS["fuels_moist"]
        self.assertEqual(M.missing_verdict_for("missing_b", spec, None, "fail"), M.WARN)

    def test_per_product_override(self):
        spec = M.PRODUCTS["fuels_dens"]
        pol = M.ProductPolicy(role="gate", missing_policy="ignore")
        self.assertEqual(M.missing_verdict_for("partial", spec, pol, "fail"), M.SKIP)


class TestProductVerdict(unittest.TestCase):
    def _summ(self, rels, byte_eq_frames=None):
        s = M.ProductSummary(key="x", kind="field")
        for i, r in enumerate(rels):
            m = M.FieldMetrics(timestep=i * 10, component="", sum_a=1.0, sum_b=1.0,
                               rel_diff=r, rmse=r, max_abs_diff=r,
                               n_diff_cells=0 if r == 0 else 1,
                               byte_equal=r == 0)
            s.series.append(m)
        s.frames_compared = len(rels)
        s.frames_byte_equal = byte_eq_frames if byte_eq_frames is not None \
            else sum(1 for r in rels if r == 0)
        return s

    def test_info_role_never_promotes(self):
        self.assertEqual(M.product_verdict(self._summ([0.5]), M.ProductPolicy()), M.INFO)

    def test_gate_rel_final(self):
        pol = M.ProductPolicy(role="gate", metric="rel_sum_final",
                              rel_pass=0.05, rel_warn=0.10)
        self.assertEqual(M.product_verdict(self._summ([0.5, 0.01]), pol), M.PASS)
        self.assertEqual(M.product_verdict(self._summ([0.01, 0.07]), pol), M.WARN)
        self.assertEqual(M.product_verdict(self._summ([0.01, 0.5]), pol), M.FAIL)

    def test_gate_worst(self):
        pol = M.ProductPolicy(role="gate", metric="rel_sum_worst",
                              rel_pass=0.05, rel_warn=0.10)
        self.assertEqual(M.product_verdict(self._summ([0.5, 0.01]), pol), M.FAIL)

    def test_gate_byte_equal(self):
        pol = M.ProductPolicy(role="gate", metric="byte_equal")
        self.assertEqual(M.product_verdict(self._summ([0.0, 0.0]), pol), M.PASS)
        self.assertEqual(M.product_verdict(self._summ([0.0, 0.1]), pol), M.FAIL)


class TestFilterStamps(unittest.TestCase):
    def test_modes(self):
        th = M.Thresholds()
        ts = [0, 10, 20, 30, 40]
        self.assertEqual(M.filter_stamps(ts, "all", th), ts)
        self.assertEqual(M.filter_stamps(ts, "final", th), [40])
        self.assertEqual(M.filter_stamps(ts, "verdict", th), [20, 30, 40])
        self.assertEqual(M.filter_stamps(ts, "last:2", th), [30, 40])
        self.assertEqual(M.filter_stamps(ts, "every:2", th), [0, 20, 40])
        self.assertEqual(M.filter_stamps([0, 10, 30], "every:2", th), [0, 30])
        with self.assertRaises(ValueError):
            M.filter_stamps(ts, "bogus", th)


if __name__ == "__main__":
    unittest.main()
