"""Automated verification tests for Paper 1 v2.2.1 log-domain and cluster-aware statistical audit."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_statistical_audit_v2_2_1 import (
    cluster_adjusted_paired_z_and_perm,
    cluster_sign_flip_permutation_p,
    format_log10_p,
    holm_bonferroni_log10,
    resample_threshold_and_target,
    run_audit,
    weighted_auroc_fast,
)


class TestStatisticalAuditV221(unittest.TestCase):
    def test_log10_z_survival_and_holm_prevent_underflow(self) -> None:
        # |Z| = 45.16 would underflow float64 to 0.0; log10 domain must stay finite near -444
        diff = np.ones(2040, dtype=np.int64)
        codes = np.arange(2040, dtype=np.int64)
        res = cluster_adjusted_paired_z_and_perm(diff, codes, n_clust=2040, n_perm=100, seed=42)
        self.assertLess(res["log10_p_cluster_z_raw"], -400.0)
        self.assertEqual(res["p_cluster_z_raw_display"], "<1e-300")
        self.assertTrue(res["p_cluster_z_underflow_below_float64"])
        self.assertFalse(res["perm_mc_holm_adjusted"])
        self.assertEqual(res["p_cluster_perm_display"], "<= 0.00990")

        adj = holm_bonferroni_log10([-444.0, -400.0, -5.0])
        self.assertAlmostEqual(adj[0], -444.0 + np.log10(3), places=10)
        self.assertAlmostEqual(adj[1], -400.0 + np.log10(2), places=10)
        self.assertAlmostEqual(adj[2], -5.0, places=10)
        self.assertEqual(format_log10_p(adj[0]), "<1e-300")

    def test_cluster_sign_flip_handles_correlated_cluster_blocks(self) -> None:
        n_disc, p_val = cluster_sign_flip_permutation_p(np.array([1, 1, 1, 1, 0, 0]))
        self.assertEqual(n_disc, 4)
        self.assertAlmostEqual(p_val, 0.125, places=12)

        n_disc_c, p_val_c = cluster_sign_flip_permutation_p(np.array([2, 2, 0]))
        self.assertEqual(n_disc_c, 2)
        self.assertAlmostEqual(p_val_c, 0.50, places=12)

    def test_cluster_adjusted_z_captures_design_effect(self) -> None:
        diff = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
        codes = np.array([0, 0, 0, 1, 1, 1, 2, 3, 4, 4])
        res = cluster_adjusted_paired_z_and_perm(diff, codes, n_clust=5, n_perm=500, seed=42)
        self.assertAlmostEqual(res["sum_sc2"], 20.0, places=12)
        self.assertAlmostEqual(res["design_effect"], 2.5, places=12)
        self.assertAlmostEqual(res["z_cluster"], 8.0 / np.sqrt(20.0), places=12)

    def test_weighted_auroc_matches_scipy_tie_average_rank(self) -> None:
        rng = np.random.default_rng(7)
        y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0])
        s = np.array([0.1, 0.2, 0.2, 0.4, 0.9, 0.3, 0.4, 0.05, 0.7, 0.5])
        w = rng.integers(1, 5, size=len(y))
        got = weighted_auroc_fast(y, s, w)
        y_exp = np.repeat(y, w)
        s_exp = np.repeat(s, w)
        u_stat, _ = stats.mannwhitneyu(s_exp[y_exp == 1], s_exp[y_exp == 0], alternative="two-sided")
        exp = float(u_stat / (np.sum(y_exp == 1) * np.sum(y_exp == 0)))
        self.assertAlmostEqual(got, exp, places=12)

    def test_zero_target_label_leakage_in_nested_bootstrap(self) -> None:
        rng = np.random.default_rng(123)
        s_rsna = rng.uniform(0, 1, size=200)
        y_rsna = (rng.uniform(0, 1, size=200) > 0.8).astype(int)
        s_nlbs = rng.uniform(0, 1, size=300)
        y_nlbs_a = (rng.uniform(0, 1, size=300) > 0.9).astype(int)
        y_nlbs_b = 1 - y_nlbs_a
        clusters = np.arange(300)

        out_a = resample_threshold_and_target(s_rsna, y_rsna, s_nlbs, y_nlbs_a, clusters, 300, n_boot=100, seed=42)
        out_b = resample_threshold_and_target(s_rsna, y_rsna, s_nlbs, y_nlbs_b, clusters, 300, n_boot=100, seed=42)
        self.assertAlmostEqual(out_a["tau"]["mean"], out_b["tau"]["mean"], places=12)
        self.assertAlmostEqual(out_a["dis"]["mean"], out_b["dis"]["mean"], places=12)

    def test_v221_audit_determinism_no_zero_pvals_and_nyu_degenerate_for(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out1 = run_audit(root=ROOT, out_dir=Path(td) / "a")
            out2 = run_audit(root=ROOT, out_dir=Path(td) / "b")
            for o in (out1, out2):
                o["generated_at_utc"] = "FIXED"
            self.assertEqual(
                hashlib.sha256(json.dumps(out1, sort_keys=True).encode()).hexdigest(),
                hashlib.sha256(json.dumps(out2, sort_keys=True).encode()).hexdigest(),
            )
            nyu = out1["models"]["nyu_fourview_pretrained"]
            self.assertTrue(nyu["false_omission_rate_exam"]["cond_cluster_boot_95ci"]["degenerate_zero_fn"])
            self.assertIsNone(nyu["false_omission_rate_exam"]["cond_cluster_boot_95ci"]["ci95_low"])
            self.assertAlmostEqual(nyu["cluster_missed_positive_149"]["cp99_ub_positive_cluster_miss"], 0.030438, places=5)
            # Zero exact 0.0 p-values across all 15 contrasts
            for pkey, rec in out1["paired_contrasts_15"].items():
                dt = rec["overall_dismissal_cluster_test"]
                self.assertLess(dt["log10_p_cluster_z_raw"], 0.0)
                self.assertLess(dt["log10_p_cluster_z_holm"], 0.0)
                self.assertNotEqual(dt["p_cluster_z_holm_display"], "0.0")
                self.assertEqual(dt["p_cluster_perm_display"], "<= 0.00002")


if __name__ == "__main__":
    unittest.main(verbosity=2)
