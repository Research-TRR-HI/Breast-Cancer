"""Automated verification tests for Paper 1 v2.2 cluster-aware statistical audit."""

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

from scripts.run_statistical_audit_v2_2 import (
    cluster_adjusted_paired_z_and_perm,
    exact_clopper_pearson_two_sided,
    exact_cluster_sign_flip_p,
    holm_bonferroni,
    resample_threshold_and_target,
    run_audit,
    weighted_auroc_fast,
)
from src.training.calibration import compute_target_recall_threshold


class TestStatisticalAuditV22(unittest.TestCase):
    def test_exact_cluster_sign_flip_handles_correlated_cluster_blocks(self) -> None:
        # Case 1: 4 discordant singleton clusters all favoring model A -> 2 / 2^4 = 0.125
        n_disc, p_val = exact_cluster_sign_flip_p(np.array([1, 1, 1, 1, 0, 0]))
        self.assertEqual(n_disc, 4)
        self.assertAlmostEqual(p_val, 0.125, places=12)

        # Case 2: 2 discordant clusters of size 2 each (S_c = +2, +2): NOT 4 independent trials!
        # Naive exam-level sign test on +4 would be 2/16 = 0.125, whereas cluster-level is 2/4 = 0.50!
        n_disc_c, p_val_c = exact_cluster_sign_flip_p(np.array([2, 2, 0]))
        self.assertEqual(n_disc_c, 2)
        self.assertAlmostEqual(p_val_c, 0.50, places=12)

    def test_cluster_adjusted_z_captures_design_effect(self) -> None:
        # 2 clusters of 3 exams each (all discordant +1) + 2 discordant singletons (+1):
        # Naive total=8, naive var=8; cluster sums S=[3,3,1,1] -> sum(S_c^2)=20 (DEFF=2.5)
        diff = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
        codes = np.array([0, 0, 0, 1, 1, 1, 2, 3, 4, 4])
        res = cluster_adjusted_paired_z_and_perm(diff, codes, n_clust=5, n_perm=5000, seed=42)
        self.assertAlmostEqual(res["sum_sc2"], 20.0, places=12)
        self.assertAlmostEqual(res["design_effect"], 2.5, places=12)
        self.assertAlmostEqual(res["z_cluster"], 8.0 / np.sqrt(20.0), places=12)
        self.assertLess(res["z_cluster"], 8.0 / np.sqrt(8.0))  # Strictly more conservative than naive

    def test_weighted_auroc_matches_scipy_tie_average_rank(self) -> None:
        rng = np.random.default_rng(7)
        y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0])
        s = np.array([0.1, 0.2, 0.2, 0.4, 0.9, 0.3, 0.4, 0.05, 0.7, 0.5])
        w = rng.integers(1, 5, size=len(y))
        got = weighted_auroc_fast(y, s, w)
        # Expand weights explicitly and verify against Mann-Whitney U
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
        self.assertAlmostEqual(out_a["tau"]["ci95_low"], out_b["tau"]["ci95_low"], places=12)
        self.assertAlmostEqual(out_a["dis"]["mean"], out_b["dis"]["mean"], places=12)

    def test_v22_audit_determinism_denominators_and_ks_omission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out1 = run_audit(root=ROOT, out_dir=Path(td) / "a")
            out2 = run_audit(root=ROOT, out_dir=Path(td) / "b")
            for o in (out1, out2):
                o["generated_at_utc"] = "FIXED"
            self.assertEqual(
                hashlib.sha256(json.dumps(out1, sort_keys=True).encode()).hexdigest(),
                hashlib.sha256(json.dumps(out2, sort_keys=True).encode()).hexdigest(),
            )
            self.assertEqual(out1["cohort"]["n_exams"], 6184)
            self.assertEqual(out1["cohort"]["n_clusters"], 5868)
            self.assertEqual(out1["cohort"]["n_pos_clusters"], 149)
            self.assertEqual(len(out1["exp1_cluster_sensitivity"]), 2)
            self.assertEqual(len(out1["paired_contrasts_15"]), 15)
            # Verify NYU cluster-level and exam-level zero-miss exact CIs
            nyu = out1["models"]["nyu_fourview_pretrained"]
            self.assertEqual(nyu["cluster_all_retained_149"]["k"], 149)
            self.assertAlmostEqual(nyu["cluster_all_retained_149"]["exact_cp95_low"], 0.97554, places=4)
            # Verify naive KS p-values are explicitly omitted
            for m, sdict in out1["descriptive_score_shifts"].items():
                self.assertTrue(sdict["ks_pvalues_omitted_due_to_nlbs_clustering"])
                self.assertNotIn("ks_neg_pvalue", sdict)
                self.assertNotIn("ks_pos_pvalue", sdict)
            # Verify Holm bounds on 15 pairs
            self.assertEqual(len(holm_bonferroni([0.0078125] * 15)), 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
