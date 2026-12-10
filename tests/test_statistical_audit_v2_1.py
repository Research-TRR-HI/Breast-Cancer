"""Automated reproducibility & statistical integrity tests for Paper 1 v2.1 audit.

Compatible with both pytest and `python -m unittest` / direct execution.
"""

from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_statistical_audit_v2_1 import (
    exact_clopper_pearson_two_sided,
    exact_mcnemar_from_arrays,
    holm_bonferroni,
    resample_threshold_and_target,
    run_audit,
)
from src.training.calibration import compute_target_recall_threshold


class TestStatisticalAuditV21(unittest.TestCase):
    def test_threshold_tie_handling_and_monotonicity(self):
        pos_scores = np.array([0.1, 0.2, 0.2, 0.5, 0.9])
        tau = compute_target_recall_threshold(pos_scores, 0.80)
        self.assertTrue(np.isclose(tau, 0.2))
        self.assertGreaterEqual(np.mean(pos_scores >= tau), 0.80)

    def test_zero_target_label_leakage_in_nested_bootstrap(self):
        rng = np.random.default_rng(7)
        s_rsna = rng.uniform(0, 1, size=200)
        y_rsna = np.array([1] * 20 + [0] * 180)
        s_nlbs = rng.uniform(0, 1, size=300)
        y_nlbs_a = np.array([1] * 30 + [0] * 270)
        y_nlbs_b = 1 - y_nlbs_a
        clusters = np.arange(300)

        res_a = resample_threshold_and_target(s_rsna, y_rsna, s_nlbs, y_nlbs_a, clusters, 300, n_boot=50, seed=42)
        res_b = resample_threshold_and_target(s_rsna, y_rsna, s_nlbs, y_nlbs_b, clusters, 300, n_boot=50, seed=42)
        self.assertEqual(res_a["tau"], res_b["tau"], "Target labels leaked into threshold estimation!")

    def test_independent_clopper_pearson_and_holm(self):
        lo, hi = exact_clopper_pearson_two_sided(151, 151, alpha=0.05)
        bt_ci = stats.binomtest(151, 151).proportion_ci(confidence_level=0.95, method="exact")
        self.assertLess(abs(lo - bt_ci.low), 1e-12)
        self.assertLess(abs(hi - bt_ci.high), 1e-12)
        self.assertEqual(round(lo * 100, 2), 97.59)
        self.assertEqual(round(hi * 100, 2), 100.00)

        raw = [0.01, 0.04, 0.03]
        adj = holm_bonferroni(raw)
        self.assertTrue(np.allclose(adj, [0.03, 0.06, 0.06]))

    def test_independent_mcnemar_exact(self):
        a = np.array([True] * 8 + [False] * 0 + [True] * 10)
        b = np.array([False] * 8 + [True] * 0 + [True] * 10)
        oa, ob, p = exact_mcnemar_from_arrays(a, b)
        self.assertEqual((oa, ob), (8, 0))
        self.assertTrue(np.isclose(p, 2.0 * (0.5 ** 8)))

    def test_full_audit_determinism_and_denominators(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "run1"
            d2 = Path(td) / "run2"
            out1 = run_audit(root=ROOT, out_dir=d1)
            out2 = run_audit(root=ROOT, out_dir=d2)
            self.assertEqual(
                out1["cohort"],
                {
                    "n_exams": 6184, "n_clusters": 5868, "n_pos": 151, "n_neg": 6033,
                    "rsna_val_calib_n": 2382, "rsna_val_calib_pos": 97,
                },
            )
            self.assertEqual(out1["models"], out2["models"])
            self.assertEqual(out1["paired_contrasts_15"], out2["paired_contrasts_15"])
            self.assertEqual(len(out1["paired_contrasts_15"]), 15)
            self.assertTrue((d1 / "stat_audit_v2_1.json").exists())
            self.assertTrue((d1 / "statistical_audit_v2_1_input_manifest.json").exists())
            self.assertTrue((d1 / "statistical_audit_v2_1_execution_log.md").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
