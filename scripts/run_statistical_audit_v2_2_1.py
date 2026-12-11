"""Reproducible Paper 1 v2.2.1 Cluster-Aware Statistical Audit (CPU-Only, Locked Inputs Only).

Upgrades v2.2 with:
  1. Log-domain cluster-adjusted paired Z survival calculations (scipy.stats.norm.logsf)
     and log10-domain Holm-Bonferroni multiplicity adjustment (eliminates float64 0.0 underflow).
  2. Explicit examination-level CP99 independence labeling + non-degenerate cluster-bootstrap
     95% CIs for false omission rate (marked degenerate_zero_fn when FN=0) + separate exact
     cluster-level 99% upper bound for missed positive clusters (out of 149 positive clusters).
  3. Clarified Monte Carlo resolution reporting for the 50,000-replicate permutation
     sensitivity check (P <= 0.00002 floor at 1/50,001, unadjusted for multiplicity).
  4. Documented cluster-level sign-flip permutation assumptions across 149 positive clusters.
  5. Complete audit verification of frozen RSNA thresholds, shared paired cluster bootstrap,
     149-cluster sensitivity, and descriptive KS D-statistics (no naive KS P values).
"""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import sklearn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.stage_c_eval import compute_auprc, compute_auroc
from src.training.calibration import clopper_pearson_upper_bound, compute_target_recall_threshold

MODELS: Tuple[str, ...] = (
    "ce_b5",
    "trust_b5",
    "dinov2_rsna",
    "resnet50_rsna",
    "gmic_pretrained",
    "nyu_fourview_pretrained",
)
N_BOOT = 2000
N_PERM_DIS = 50000
SEED = 42
PERM_FLOOR = 1.0 / (N_PERM_DIS + 1.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_clopper_pearson_two_sided(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def weighted_auroc_fast(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    """Fast exact weighted ROC-AUC using vectorized average-rank tie handling."""
    order = np.argsort(scores, kind="mergesort")
    y_s = y[order]
    w_s = weights[order].astype(np.float64)
    s_s = scores[order]

    pos_w = w_s * y_s
    neg_w = w_s * (1.0 - y_s)
    tot_pos = float(pos_w.sum())
    tot_neg = float(neg_w.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")

    group_starts = np.flatnonzero(np.r_[True, s_s[1:] != s_s[:-1]])
    grp_pos = np.add.reduceat(pos_w, group_starts)
    grp_neg = np.add.reduceat(neg_w, group_starts)
    cum_neg_before = np.cumsum(grp_neg) - grp_neg
    concordant = float(np.sum(grp_pos * (cum_neg_before + 0.5 * grp_neg)))
    return float(concordant / (tot_pos * tot_neg))


def cluster_sign_flip_permutation_p(cluster_diffs: np.ndarray) -> Tuple[int, float]:
    """Exact two-sided cluster-level sign-flip permutation p-value via dynamic programming.

    Valid under H0 of independent clusters and within-cluster sign symmetry / exchangeability
    of discordant paired differences S_c around zero. Each cluster c flips as a single unit.
    """
    S = np.asarray(cluster_diffs, dtype=np.int64)
    disc = np.abs(S[S != 0])
    n_disc_clusters = int(len(disc))
    if n_disc_clusters == 0:
        return 0, 1.0
    obs = int(abs(S.sum()))
    dp: Dict[int, int] = {0: 1}
    for v in disc.tolist():
        ndp: Dict[int, int] = {}
        for k, cnt in dp.items():
            ndp[k + v] = ndp.get(k + v, 0) + cnt
            ndp[k - v] = ndp.get(k - v, 0) + cnt
        dp = ndp
    total_ways = sum(dp.values())
    extreme_ways = sum(cnt for k, cnt in dp.items() if abs(k) >= obs)
    return n_disc_clusters, float(extreme_ways / total_ways)


def format_log10_p(log10_p: float) -> str:
    if log10_p >= -3.0:
        return f"{10.0 ** log10_p:.4f}"
    if log10_p < -300.0:
        return "<1e-300"
    return f"{10.0 ** log10_p:.2e}"


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float((m - rank) * arr[idx]))
        prev = max(prev, val)
        adj[idx] = prev
    return [float(x) for x in adj]


def holm_bonferroni_log10(log10_pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down multiplicity adjustment evaluated purely in log10 domain."""
    m = len(log10_pvals)
    arr = np.asarray(log10_pvals, dtype=np.float64)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    prev = -float("inf")
    for rank, idx in enumerate(order):
        val = min(0.0, float(arr[idx]) + math.log10(m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return [float(x) for x in adj]


def cluster_adjusted_paired_z_and_perm(
    diff_exam: np.ndarray,
    cluster_codes: np.ndarray,
    n_clust: int,
    n_perm: int = N_PERM_DIS,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Cluster-adjusted paired binary score test (Obuchowski-family cluster sum H0 variance) + log-domain P."""
    S_c = np.bincount(cluster_codes, weights=diff_exam.astype(np.float64), minlength=n_clust)
    obs_sum = float(S_c.sum())
    sum_sc2 = float(np.sum(S_c**2))
    naive_disc = int(np.sum(diff_exam != 0))
    deff = float(sum_sc2 / naive_disc) if naive_disc > 0 else 1.0
    z_cl = float(obs_sum / np.sqrt(sum_sc2)) if sum_sc2 > 0.0 else 0.0

    # Log-domain two-sided normal survival prevents IEEE-754 0.0 underflow when |Z| > 38
    if sum_sc2 > 0.0:
        ln_p_z = math.log(2.0) + float(stats.norm.logsf(abs(z_cl)))
        log10_p_z = min(0.0, ln_p_z / math.log(10.0))
        p_z_float_clamped = float(max(1e-308, math.exp(ln_p_z))) if ln_p_z > -708.0 else None
    else:
        ln_p_z = 0.0
        log10_p_z = 0.0
        p_z_float_clamped = 1.0

    # Unadjusted Monte Carlo cluster sign-flip sensitivity check (resolution bounded at 1 / (n_perm + 1))
    nz = S_c[S_c != 0]
    exceed = 0
    if len(nz) == 0:
        p_perm_mc = 1.0
        p_perm_display = "1.0000"
    else:
        rng = np.random.default_rng(seed)
        chunk = 10000
        remaining = n_perm
        while remaining > 0:
            cur = min(chunk, remaining)
            signs = rng.choice((-1.0, 1.0), size=(cur, len(nz)))
            perm_sums = np.abs(signs @ nz)
            exceed += int(np.sum(perm_sums >= abs(obs_sum) - 1e-12))
            remaining -= cur
        p_perm_mc = float((1 + exceed) / (n_perm + 1))
        p_perm_display = f"<= {1.0 / (n_perm + 1):.5f}" if exceed == 0 else f"{p_perm_mc:.5f}"

    return {
        "n_discordant_clusters": int(np.sum(S_c != 0)),
        "naive_discordant_exams": naive_disc,
        "obs_cluster_diff_sum": int(round(obs_sum)),
        "sum_sc2": sum_sc2,
        "design_effect": deff,
        "z_cluster": z_cl,
        "log10_p_cluster_z_raw": float(log10_p_z),
        "p_cluster_z_raw_display": format_log10_p(log10_p_z),
        "p_cluster_z_underflow_below_float64": bool(log10_p_z <= -300.0),
        "p_cluster_z_raw_float_if_representable": p_z_float_clamped,
        "perm_mc_exceed_count": exceed,
        "n_perm": n_perm,
        "perm_mc_floor": float(1.0 / (n_perm + 1)),
        "p_cluster_perm_mc": p_perm_mc,
        "p_cluster_perm_display": p_perm_display,
        "perm_mc_holm_adjusted": False,
    }


def resample_threshold_and_target(
    s_rsna: np.ndarray,
    y_rsna: np.ndarray,
    s_nlbs: np.ndarray,
    y_nlbs: np.ndarray,
    cluster_codes: np.ndarray,
    n_clust: int,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    target_recall: float = 0.98,
) -> Dict[str, Any]:
    """Two-stage nested bootstrap: patient-level RSNA threshold -> cluster-level NLBS eval.

    NLBS labels (y_nlbs) are strictly excluded from threshold estimation.
    """
    rng = np.random.default_rng(seed)
    n_rsna = len(y_rsna)
    pos_mask = y_nlbs == 1
    neg_mask = y_nlbs == 0

    taus, sens_list, spec_list, dis_list = [], [], [], []
    for _ in range(n_boot):
        r_idx = rng.integers(0, n_rsna, size=n_rsna)
        yr = y_rsna[r_idx]
        if yr.sum() == 0:
            continue
        tau_star = compute_target_recall_threshold(s_rsna[r_idx][yr == 1], target_recall)
        c_weights = np.bincount(rng.integers(0, n_clust, size=n_clust), minlength=n_clust)
        w = c_weights[cluster_codes]
        dis_star = s_nlbs < tau_star
        ret_star = ~dis_star
        taus.append(float(tau_star))
        sens_list.append(float(w[pos_mask & ret_star].sum() / w[pos_mask].sum()))
        spec_list.append(float(w[neg_mask & dis_star].sum() / w[neg_mask].sum()))
        dis_list.append(float(w[dis_star].sum() / w.sum()))

    def _ci(vals: List[float]) -> Dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(a)),
            "ci95_low": float(np.percentile(a, 2.5)),
            "ci95_high": float(np.percentile(a, 97.5)),
        }

    return {
        "n_valid_reps": len(taus),
        "tau": _ci(taus),
        "sens": _ci(sens_list),
        "spec": _ci(spec_list),
        "dis": _ci(dis_list),
    }


def _ci_dict(vals: np.ndarray, point: float | None = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "mean": float(np.mean(vals)),
        "ci95_low": float(np.percentile(vals, 2.5)),
        "ci95_high": float(np.percentile(vals, 97.5)),
    }
    if point is not None:
        out["point"] = float(point)
    return out


def run_audit(root: Path = ROOT, out_dir: Path | None = None) -> Dict[str, Any]:
    if out_dir is None:
        out_dir = root / "reports" / "paper1" / "statistical_audit_v2_2_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = root / "reports/paper1/six_model_final/six_model_summary.json"
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)

    elig_path = root / "datasets/paper1/nlbs_4view_study_eligibility.csv"
    exam_path = root / "datasets/nlbs/exam_manifest.csv"
    elig = pd.read_csv(elig_path)
    elig4 = elig[elig["is_4view_eligible"] == True][["StudyInstanceUID", "split_cluster_id"]].drop_duplicates("StudyInstanceUID")
    exam_man = pd.read_csv(exam_path)[["StudyInstanceUID", "exam_cancer"]].drop_duplicates("StudyInstanceUID")
    nlbs_meta = elig4.merge(exam_man, on="StudyInstanceUID", how="inner").sort_values("StudyInstanceUID").reset_index(drop=True)
    assert len(nlbs_meta) == 6184
    assert int(nlbs_meta["exam_cancer"].sum()) == 151

    input_records: List[Dict[str, Any]] = [
        {"path": str(summary_path.relative_to(root)), "sha256": sha256_file(summary_path), "rows": None},
        {"path": str(elig_path.relative_to(root)), "sha256": sha256_file(elig_path), "rows": int(len(elig))},
        {"path": str(exam_path.relative_to(root)), "sha256": sha256_file(exam_path), "rows": int(len(exam_man))},
    ]

    nlbs_dfs: Dict[str, pd.DataFrame] = {}
    rsna_dfs: Dict[str, pd.DataFrame] = {}
    for m in MODELS:
        lp_path = root / f"reports/paper1/six_model_final/locked_nlbs/{m}_locked_nlbs_predictions.csv"
        rs_path = root / f"reports/paper1/six_model_final/inputs/{m}_rsna.csv"
        lp = pd.read_csv(lp_path)
        rs = pd.read_csv(rs_path)
        assert len(rs) == 2382 and int(rs["cancer"].sum()) == 97
        merged = nlbs_meta.merge(lp[["StudyInstanceUID", "score"]], on="StudyInstanceUID", how="inner").sort_values("StudyInstanceUID").reset_index(drop=True)
        assert len(merged) == 6184
        nlbs_dfs[m] = merged
        rsna_dfs[m] = rs
        input_records.append({"path": str(lp_path.relative_to(root)), "sha256": sha256_file(lp_path), "rows": int(len(lp))})
        input_records.append({"path": str(rs_path.relative_to(root)), "sha256": sha256_file(rs_path), "rows": int(len(rs))})

    _, cluster_codes = np.unique(nlbs_meta["split_cluster_id"].values, return_inverse=True)
    n_clust = int(cluster_codes.max() + 1)
    assert n_clust == 5868
    y_nlbs = nlbs_meta["exam_cancer"].values.astype(np.int64)
    pos_mask = y_nlbs == 1
    neg_mask = y_nlbs == 0

    _, pos_cluster_codes = np.unique(nlbs_meta.loc[pos_mask, "split_cluster_id"].values, return_inverse=True)
    n_pos_clust = int(pos_cluster_codes.max() + 1)
    assert n_pos_clust == 149

    audit_out: Dict[str, Any] = {
        "schema_version": "paper1_statistical_audit_v2_2_1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_perm_dismissal": N_PERM_DIS,
        "cohort": {
            "n_exams": 6184,
            "n_clusters": 5868,
            "n_pos": 151,
            "n_pos_clusters": 149,
            "n_neg": 6033,
            "rsna_val_calib_n": 2382,
            "rsna_val_calib_pos": 97,
        },
        "models": {},
        "exp1_cluster_sensitivity": {},
        "paired_contrasts_15": {},
        "descriptive_score_shifts": {},
    }

    rng_shared = np.random.default_rng(SEED)
    shared_c_weights = np.vstack(
        [np.bincount(rng_shared.integers(0, n_clust, size=n_clust), minlength=n_clust) for _ in range(N_BOOT)]
    )

    retained_98_map: Dict[str, np.ndarray] = {}
    dismissed_98_map: Dict[str, np.ndarray] = {}
    boot_auroc_map: Dict[str, np.ndarray] = {}
    boot_sens_map: Dict[str, np.ndarray] = {}
    boot_spec_map: Dict[str, np.ndarray] = {}
    boot_dis_map: Dict[str, np.ndarray] = {}

    for m in MODELS:
        rs = rsna_dfs[m]
        y_rsna = rs["cancer"].values.astype(np.int64)
        s_rsna = rs["score"].values.astype(np.float64)
        tau98 = compute_target_recall_threshold(s_rsna[y_rsna == 1], 0.98)
        tau95 = compute_target_recall_threshold(s_rsna[y_rsna == 1], 0.95)
        assert abs(tau98 - summary["rsna_source_eval"][m]["full_val_calib_thresholds"]["target_98"]) < 1e-12
        assert abs(tau95 - summary["rsna_source_eval"][m]["full_val_calib_thresholds"]["target_95"]) < 1e-12

        s_nlbs = nlbs_dfs[m]["score"].values.astype(np.float64)
        dis98 = s_nlbs < tau98
        ret98 = ~dis98
        retained_98_map[m] = ret98
        dismissed_98_map[m] = dis98

        tp = int(np.sum(ret98 & pos_mask))
        fn = int(np.sum(dis98 & pos_mask))
        tn = int(np.sum(dis98 & neg_mask))
        fp = int(np.sum(ret98 & neg_mask))
        t98_ref = summary["nlbs_common_4view_primary"]["models"][m]["target_98"]
        assert tp == t98_ref["detected_cancers"]
        assert fn == t98_ref["missed_cancers"]
        assert tn == t98_ref["n_dismissed"] - t98_ref["missed_cancers"]
        assert fp == t98_ref["n_retained"] - t98_ref["detected_cancers"]

        auroc_pt = float(compute_auroc(y_nlbs, s_nlbs))
        auprc_pt = float(compute_auprc(y_nlbs, s_nlbs))
        assert abs(auroc_pt - weighted_auroc_fast(y_nlbs, s_nlbs, np.ones_like(y_nlbs))) < 1e-12

        # Examination-level binomial upper bound on FOR (conditional on independent exam assumption)
        exam_for_pt = float(fn / (tn + fn))
        cp99_ub_exam = float(clopper_pearson_upper_bound(fn, tn + fn, confidence=0.99))
        cp95_lo, cp95_hi = exact_clopper_pearson_two_sided(tp, tp + fn, alpha=0.05)

        # Cluster-level endpoints across N = 149 positive clusters
        pos_ret = ret98[pos_mask].astype(np.int64)
        cl_all_ret = np.array([bool(np.all(pos_ret[pos_cluster_codes == c] == 1)) for c in range(n_pos_clust)])
        k_cl_ret = int(np.sum(cl_all_ret))
        k_cl_miss = n_pos_clust - k_cl_ret
        cl_cp95_lo, cl_cp95_hi = exact_clopper_pearson_two_sided(k_cl_ret, n_pos_clust, alpha=0.05)
        cl_miss_cp95_lo, cl_miss_cp95_hi = exact_clopper_pearson_two_sided(k_cl_miss, n_pos_clust, alpha=0.05)
        cl_miss_cp99_ub = float(clopper_pearson_upper_bound(k_cl_miss, n_pos_clust, confidence=0.99))

        b_auc = np.empty(N_BOOT, dtype=np.float64)
        b_sens = np.empty(N_BOOT, dtype=np.float64)
        b_spec = np.empty(N_BOOT, dtype=np.float64)
        b_dis = np.empty(N_BOOT, dtype=np.float64)
        b_for = np.empty(N_BOOT, dtype=np.float64)
        for b in range(N_BOOT):
            w = shared_c_weights[b][cluster_codes]
            b_auc[b] = weighted_auroc_fast(y_nlbs, s_nlbs, w)
            b_sens[b] = w[pos_mask & ret98].sum() / w[pos_mask].sum()
            b_spec[b] = w[neg_mask & dis98].sum() / w[neg_mask].sum()
            w_dis_tot = w[dis98].sum()
            b_dis[b] = w_dis_tot / w.sum()
            b_for[b] = (w[pos_mask & dis98].sum() / w_dis_tot) if w_dis_tot > 0 else float("nan")

        if fn == 0:
            for_boot_block: Dict[str, Any] = {
                "point": 0.0,
                "degenerate_zero_fn": True,
                "ci95_low": None,
                "ci95_high": None,
                "note": "Zero observed missed cancers (FN=0) yield degenerate bootstrap replicates; no synthetic bootstrap bound reported.",
            }
        else:
            valid_for = b_for[np.isfinite(b_for)]
            for_boot_block = _ci_dict(valid_for, exam_for_pt)
            for_boot_block["degenerate_zero_fn"] = False

        boot_auroc_map[m] = b_auc
        boot_sens_map[m] = b_sens
        boot_spec_map[m] = b_spec
        boot_dis_map[m] = b_dis

        nested = resample_threshold_and_target(
            s_rsna=s_rsna, y_rsna=y_rsna, s_nlbs=s_nlbs, y_nlbs=y_nlbs,
            cluster_codes=cluster_codes, n_clust=n_clust, n_boot=N_BOOT, seed=SEED, target_recall=0.98
        )

        ks_neg_d = float(stats.ks_2samp(s_nlbs[neg_mask], s_rsna[y_rsna == 0]).statistic)
        ks_pos_d = float(stats.ks_2samp(s_nlbs[pos_mask], s_rsna[y_rsna == 1]).statistic)
        audit_out["descriptive_score_shifts"][m] = {
            "neg_median_shift": float(np.median(s_nlbs[neg_mask]) - np.median(s_rsna[y_rsna == 0])),
            "pos_median_shift": float(np.median(s_nlbs[pos_mask]) - np.median(s_rsna[y_rsna == 1])),
            "ks_neg_stat": ks_neg_d,
            "ks_pos_stat": ks_pos_d,
            "ks_pvalues_omitted_due_to_nlbs_clustering": True,
        }

        audit_out["models"][m] = {
            "tau98": float(tau98),
            "tau95": float(tau95),
            "auroc": auroc_pt,
            "auprc": auprc_pt,
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
            "overall_dismissal": float((tn + fn) / len(y_nlbs)),
            "false_omission_rate_exam": {
                "point": exam_for_pt,
                "fn": fn,
                "n_dismissed": tn + fn,
                "cp99_ub_exam_independent": cp99_ub_exam,
                "assumption": "Assumes independent dismissed examinations; not cluster-adjusted.",
                "cond_cluster_boot_95ci": for_boot_block,
            },
            "exact_cp95_sens_exam": {"k": tp, "n": tp + fn, "ci95_low": cp95_lo, "ci95_high": cp95_hi},
            "cluster_all_retained_149": {
                "k": k_cl_ret,
                "n": n_pos_clust,
                "rate": float(k_cl_ret / n_pos_clust),
                "exact_cp95_low": cl_cp95_lo,
                "exact_cp95_high": cl_cp95_hi,
            },
            "cluster_missed_positive_149": {
                "k_missed_clusters": k_cl_miss,
                "n_positive_clusters": n_pos_clust,
                "miss_rate": float(k_cl_miss / n_pos_clust),
                "exact_cp95_low": cl_miss_cp95_lo,
                "exact_cp95_high": cl_miss_cp95_hi,
                "cp99_ub_positive_cluster_miss": cl_miss_cp99_ub,
                "note": "Exact binomial upper bound at the positive-cluster unit (N=149 clusters), distinct from exam-level false omission rate.",
            },
            "cond_cluster_boot_95ci": {
                "auroc": _ci_dict(b_auc, auroc_pt),
                "sens": _ci_dict(b_sens, float(tp / (tp + fn))),
                "spec": _ci_dict(b_spec, float(tn / (tn + fp))),
                "dis": _ci_dict(b_dis, float((tn + fn) / len(y_nlbs))),
            },
            "nested_two_stage_boot_95ci": nested,
        }

    # Exp 1 fine-tuned cluster-level sensitivity
    exp1_specs = [
        ("gmic_rsna_finetuned", "reports/paper1/expanded/exp1/predictions_locked/gmic_rsna_finetuned_locked_nlbs_predictions.csv",
         "reports/paper1/expanded/exp1/gmic_rsna_finetuned_nlbs_evaluation.json"),
        ("nyu_fourview_rsna_finetuned", "reports/paper1/expanded/exp1/predictions_locked/nyu_fourview_rsna_finetuned_locked_nlbs_predictions.csv",
         "reports/paper1/expanded/exp1/nyu_fourview_rsna_finetuned_nlbs_evaluation.json"),
    ]
    for em, csv_rel, json_rel in exp1_specs:
        ep_path = root / csv_rel
        ej_path = root / json_rel
        assert ep_path.exists() and ej_path.exists(), f"Missing Exp 1 locked artifacts for {em}"
        input_records.append({"path": csv_rel, "sha256": sha256_file(ep_path), "rows": int(len(pd.read_csv(ep_path)))})
        with open(ej_path, encoding="utf-8") as f:
            ej = json.load(f)
        tau_e = float(ej["nlbs_common_4view_primary"]["target_98"]["threshold"])
        ep_df = pd.read_csv(ep_path)
        sc_col = "score" if "score" in ep_df.columns else [c for c in ep_df.columns if "score" in c.lower()][0]
        em_merged = nlbs_meta.merge(ep_df[["StudyInstanceUID", sc_col]], on="StudyInstanceUID", how="inner").sort_values("StudyInstanceUID").reset_index(drop=True)
        pos_ret_e = (em_merged[sc_col].values >= tau_e)[pos_mask].astype(np.int64)
        cl_all_e = np.array([bool(np.all(pos_ret_e[pos_cluster_codes == c] == 1)) for c in range(n_pos_clust)])
        k_e = int(np.sum(cl_all_e))
        k_miss_e = n_pos_clust - k_e
        lo_e, hi_e = exact_clopper_pearson_two_sided(k_e, n_pos_clust, alpha=0.05)
        ub_miss_e = float(clopper_pearson_upper_bound(k_miss_e, n_pos_clust, confidence=0.99))
        audit_out["exp1_cluster_sensitivity"][em] = {
            "tau98": tau_e,
            "exam_retained_151": int(pos_ret_e.sum()),
            "cluster_all_retained_149": k_e,
            "rate": float(k_e / n_pos_clust),
            "exact_cp95_low": lo_e,
            "exact_cp95_high": hi_e,
            "cluster_missed_positive_149": k_miss_e,
            "cp99_ub_positive_cluster_miss": ub_miss_e,
        }

    # All 15 paired contrasts with cluster-aware CIs, sign-flip cluster permutation, and log-domain Holm Z tests
    pair_keys: List[str] = []
    raw_p_sens_cl: List[float] = []
    raw_log10_p_dis_z: List[float] = []
    pair_records: Dict[str, Dict[str, Any]] = {}

    for i in range(len(MODELS)):
        for j in range(i + 1, len(MODELS)):
            ma, mb = MODELS[i], MODELS[j]
            pkey = f"{ma}_minus_{mb}"
            pair_keys.append(pkey)

            pt_da = audit_out["models"][ma]["auroc"] - audit_out["models"][mb]["auroc"]
            pt_ds = audit_out["models"][ma]["sensitivity"] - audit_out["models"][mb]["sensitivity"]
            pt_dsp = audit_out["models"][ma]["specificity"] - audit_out["models"][mb]["specificity"]
            pt_dd = audit_out["models"][ma]["overall_dismissal"] - audit_out["models"][mb]["overall_dismissal"]

            diff_pos = retained_98_map[ma][pos_mask].astype(np.int64) - retained_98_map[mb][pos_mask].astype(np.int64)
            pos_cl_sums = np.bincount(pos_cluster_codes, weights=diff_pos, minlength=n_pos_clust).astype(np.int64)
            n_disc_pos_cl, p_sens_cl = cluster_sign_flip_permutation_p(pos_cl_sums)

            diff_dis = dismissed_98_map[ma].astype(np.int64) - dismissed_98_map[mb].astype(np.int64)
            dis_cl_test = cluster_adjusted_paired_z_and_perm(diff_dis, cluster_codes, n_clust, n_perm=N_PERM_DIS, seed=SEED)

            raw_p_sens_cl.append(p_sens_cl)
            raw_log10_p_dis_z.append(dis_cl_test["log10_p_cluster_z_raw"])

            pair_records[pkey] = {
                "delta_auroc": _ci_dict(boot_auroc_map[ma] - boot_auroc_map[mb], pt_da),
                "delta_sens98": _ci_dict(boot_sens_map[ma] - boot_sens_map[mb], pt_ds),
                "delta_spec98": _ci_dict(boot_spec_map[ma] - boot_spec_map[mb], pt_dsp),
                "delta_dis98": _ci_dict(boot_dis_map[ma] - boot_dis_map[mb], pt_dd),
                "cancer_retention_cluster_test": {
                    "only_a_exams": int(np.sum(diff_pos == 1)),
                    "only_b_exams": int(np.sum(diff_pos == -1)),
                    "n_discordant_positive_clusters": n_disc_pos_cl,
                    "method": "Cluster-level sign-flip permutation assuming independent clusters and within-cluster sign symmetry under H0",
                    "p_cluster_perm_raw": p_sens_cl,
                },
                "overall_dismissal_cluster_test": dis_cl_test,
            }

    holm_sens_cl = holm_bonferroni(raw_p_sens_cl)
    holm_log10_dis_z = holm_bonferroni_log10(raw_log10_p_dis_z)
    for idx, pkey in enumerate(pair_keys):
        pair_records[pkey]["cancer_retention_cluster_test"]["p_cluster_perm_holm"] = holm_sens_cl[idx]
        lp_adj = holm_log10_dis_z[idx]
        pair_records[pkey]["overall_dismissal_cluster_test"]["log10_p_cluster_z_holm"] = lp_adj
        pair_records[pkey]["overall_dismissal_cluster_test"]["p_cluster_z_holm_display"] = format_log10_p(lp_adj)
        pair_records[pkey]["overall_dismissal_cluster_test"]["p_cluster_z_holm_float_if_representable"] = (
            float(max(1e-308, 10.0**lp_adj)) if lp_adj > -300.0 else None
        )
        audit_out["paired_contrasts_15"][pkey] = pair_records[pkey]

    stat_json_path = out_dir / "stat_audit_v2_2_1.json"
    stat_json_path.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "paper1_statistical_audit_v2_2_1_manifest",
        "generated_at_utc": audit_out["generated_at_utc"],
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": stats.__dict__.get("__version__") or __import__("scipy").__version__,
            "scikit_learn": sklearn.__version__,
        },
        "config": {"seed": SEED, "n_boot": N_BOOT, "n_perm_dismissal": N_PERM_DIS, "target_recall": 0.98, "alpha": 0.05},
        "inputs": input_records,
        "outputs": {
            "stat_audit_v2_2_1_json_sha256": sha256_file(stat_json_path),
        },
    }
    (out_dir / "statistical_audit_v2_2_1_input_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    log_lines = [
        "# Statistical Audit v2.2.1 Execution Log (Log-Domain & Cluster-Unit Upgrades)",
        "",
        f"- **Generated (UTC):** `{audit_out['generated_at_utc']}`",
        "- **Command:** `python scripts/run_statistical_audit_v2_2_1.py`",
        f"- **Software:** Python `{manifest['software']['python']}`, SciPy `{manifest['software']['scipy']}`, NumPy `{manifest['software']['numpy']}`, pandas `{manifest['software']['pandas']}`, scikit-learn `{manifest['software']['scikit_learn']}`",
        f"- **Seed / Bootstrap / MC Perm Floor:** `seed = {SEED}`, `B = {N_BOOT}`, `R_perm = {N_PERM_DIS}` (`floor = {1.0/(N_PERM_DIS+1):.5f}`)",
        f"- **Outputs:** `reports/paper1/statistical_audit_v2_2_1/stat_audit_v2_2_1.json` (`sha256: {manifest['outputs']['stat_audit_v2_2_1_json_sha256']}`)",
        "",
        "## Model FOR, Exam CP99 UB, & Cluster-Level 149-Cluster Miss Upper Bounds",
        "| Model | FOR (FN/Dis) | FOR Cond Cluster 95% CI | Exam CP99 UB* | Cluster Miss (149) | Cluster Miss CP99 UB |",
        "|---|---|---|---:|---|---:|",
    ]
    for m in MODELS:
        r = audit_out["models"][m]
        fr = r["false_omission_rate_exam"]
        fb = fr["cond_cluster_boot_95ci"]
        fb_str = "Degenerate (FN=0)" if fb["degenerate_zero_fn"] else f"({fb['ci95_low']*100:.2f}%, {fb['ci95_high']*100:.2f}%)"
        cm = r["cluster_missed_positive_149"]
        log_lines.append(
            f"| `{m}` | {fr['point']*100:.2f}% ({fr['fn']}/{fr['n_dismissed']}) | {fb_str} "
            f"| {fr['cp99_ub_exam_independent']*100:.2f}% | {cm['k_missed_clusters']}/149 ({cm['miss_rate']*100:.2f}%) | {cm['cp99_ub_positive_cluster_miss']*100:.2f}% |"
        )
    log_lines.append("")
    log_lines.append("*Note: Exam CP99 UB assumes independent dismissed examinations; Cluster Miss CP99 UB bounds positive clusters with >=1 missed cancer among N=149 positive clusters.")
    (out_dir / "statistical_audit_v2_2_1_execution_log.md").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return audit_out


if __name__ == "__main__":
    run_audit()
    print("Completed statistical audit v2.2.1 cleanly.")
