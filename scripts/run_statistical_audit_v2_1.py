"""Reproducible Paper 1 v2.1 Statistical Audit (CPU-Only, Locked Inputs Only).

Independently verifies:
  1. Frozen RSNA thresholds (tau_98, tau_95) via src/training/calibration.py.
  2. NLBS common four-view metrics (N=6,184, 5,868 split_cluster_id clusters, 151 cancers).
  3. Exact two-sided Clopper-Pearson 95% binomial CIs for sensitivity.
  4. Conditional 2,000-replicate cluster bootstrap 95% CIs (seed=42).
  5. Two-stage nested cluster bootstrap (B=2,000, seed=42) propagating source
     threshold-estimation uncertainty from RSNA val_calib (2,382 patients, 97 cancers).
  6. Complete 15-pair McNemar exact tests (cancer retention & overall dismissal at 98%)
     with Holm-Bonferroni multiplicity adjustment across each 15-pair family.
  7. SHA-256 input manifest and reproducible execution log.
"""

from datetime import datetime, timezone
import hashlib
import json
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
SEED = 42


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


def exact_mcnemar_from_arrays(a_pos: np.ndarray, b_pos: np.ndarray) -> Tuple[int, int, float]:
    only_a = int(np.sum(a_pos & (~b_pos)))
    only_b = int(np.sum((~a_pos) & b_pos))
    total = only_a + only_b
    if total == 0:
        return only_a, only_b, 1.0
    p_val = float(stats.binomtest(min(only_a, only_b), total, 0.5).pvalue)
    return only_a, only_b, p_val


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
    """Run two-stage nested bootstrap: patient-level RSNA threshold -> cluster-level NLBS eval.

    Note: NLBS labels (y_nlbs) are strictly excluded from threshold estimation and used
    only to evaluate retrospective metrics after tau_star is determined.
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


def run_audit(root: Path = ROOT, out_dir: Path | None = None) -> Dict[str, Any]:
    if out_dir is None:
        out_dir = root / "reports" / "paper1" / "statistical_audit_v2_1"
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

    audit_out: Dict[str, Any] = {
        "schema_version": "paper1_statistical_audit_v2_1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "cohort": {"n_exams": 6184, "n_clusters": 5868, "n_pos": 151, "n_neg": 6033, "rsna_val_calib_n": 2382, "rsna_val_calib_pos": 97},
        "models": {},
        "paired_contrasts_15": {},
    }

    retained_98_map: Dict[str, np.ndarray] = {}
    dismissed_98_map: Dict[str, np.ndarray] = {}
    scores_map: Dict[str, np.ndarray] = {}

    for m in MODELS:
        rs = rsna_dfs[m]
        y_rsna = rs["cancer"].values.astype(np.int64)
        s_rsna = rs["score"].values.astype(np.float64)
        tau98 = compute_target_recall_threshold(s_rsna[y_rsna == 1], 0.98)
        tau95 = compute_target_recall_threshold(s_rsna[y_rsna == 1], 0.95)
        assert abs(tau98 - summary["rsna_source_eval"][m]["full_val_calib_thresholds"]["target_98"]) < 1e-12
        assert abs(tau95 - summary["rsna_source_eval"][m]["full_val_calib_thresholds"]["target_95"]) < 1e-12

        s_nlbs = nlbs_dfs[m]["score"].values.astype(np.float64)
        scores_map[m] = s_nlbs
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
        cp_ub99 = float(clopper_pearson_upper_bound(fn, tn + fn, confidence=0.99))
        cp95_lo, cp95_hi = exact_clopper_pearson_two_sided(tp, tp + fn, alpha=0.05)

        # Conditional cluster bootstrap (seed=42, B=2000)
        rng_cond = np.random.default_rng(SEED)
        c_sens, c_spec, c_dis = [], [], []
        for _ in range(N_BOOT):
            cw = np.bincount(rng_cond.integers(0, n_clust, size=n_clust), minlength=n_clust)
            w = cw[cluster_codes]
            c_sens.append(float(w[pos_mask & ret98].sum() / w[pos_mask].sum()))
            c_spec.append(float(w[neg_mask & dis98].sum() / w[neg_mask].sum()))
            c_dis.append(float(w[dis98].sum() / w.sum()))

        nested = resample_threshold_and_target(
            s_rsna=s_rsna, y_rsna=y_rsna, s_nlbs=s_nlbs, y_nlbs=y_nlbs,
            cluster_codes=cluster_codes, n_clust=n_clust, n_boot=N_BOOT, seed=SEED, target_recall=0.98
        )

        audit_out["models"][m] = {
            "tau98": float(tau98),
            "tau95": float(tau95),
            "auroc": auroc_pt,
            "auprc": auprc_pt,
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
            "overall_dismissal": float((tn + fn) / len(y_nlbs)),
            "false_omission_rate": float(fn / (tn + fn)),
            "cp99_ub_missed_prev": cp_ub99,
            "exact_cp95_sens": {"ci95_low": cp95_lo, "ci95_high": cp95_hi},
            "cond_cluster_boot_95ci": {
                "sens": {"ci95_low": float(np.percentile(c_sens, 2.5)), "ci95_high": float(np.percentile(c_sens, 97.5))},
                "spec": {"ci95_low": float(np.percentile(c_spec, 2.5)), "ci95_high": float(np.percentile(c_spec, 97.5))},
                "dis": {"ci95_low": float(np.percentile(c_dis, 2.5)), "ci95_high": float(np.percentile(c_dis, 97.5))},
            },
            "nested_two_stage_boot_95ci": nested,
        }

    # Reproduce all 15 pairwise contrasts + McNemar exact tests + Holm-Bonferroni
    pair_keys: List[str] = []
    raw_p_sens: List[float] = []
    raw_p_dis: List[float] = []
    pair_records: Dict[str, Dict[str, Any]] = {}

    for i in range(len(MODELS)):
        for j in range(i + 1, len(MODELS)):
            ma, mb = MODELS[i], MODELS[j]
            pkey = f"{ma}_minus_{mb}"
            pair_keys.append(pkey)

            sa_pos = retained_98_map[ma][pos_mask]
            sb_pos = retained_98_map[mb][pos_mask]
            s_only_a, s_only_b, p_sens = exact_mcnemar_from_arrays(sa_pos, sb_pos)

            da_all = dismissed_98_map[ma]
            db_all = dismissed_98_map[mb]
            d_only_a, d_only_b, p_dis = exact_mcnemar_from_arrays(da_all, db_all)

            ref_c = summary["nlbs_common_4view_primary"]["paired_contrasts"][pkey]
            assert s_only_a == ref_c["mcnemar_cancer_retained_98"]["only_a"]
            assert s_only_b == ref_c["mcnemar_cancer_retained_98"]["only_b"]
            assert abs(p_sens - ref_c["mcnemar_cancer_retained_98"]["p_value"]) < 1e-12
            assert d_only_a == ref_c["mcnemar_dismissed_98"]["only_a"]
            assert d_only_b == ref_c["mcnemar_dismissed_98"]["only_b"]

            raw_p_sens.append(p_sens)
            raw_p_dis.append(p_dis)
            pair_records[pkey] = {
                "delta_auroc": ref_c["delta_auroc"],
                "delta_sens98": ref_c["delta_sens98"],
                "delta_dis98": ref_c["delta_dis98"],
                "mcnemar_sens98_only_a": s_only_a,
                "mcnemar_sens98_only_b": s_only_b,
                "mcnemar_sens98_p_raw": p_sens,
                "mcnemar_dis98_only_a": d_only_a,
                "mcnemar_dis98_only_b": d_only_b,
                "mcnemar_dis98_p_raw": p_dis,
            }

    holm_sens = holm_bonferroni(raw_p_sens)
    holm_dis = holm_bonferroni(raw_p_dis)
    for idx, pkey in enumerate(pair_keys):
        pair_records[pkey]["mcnemar_sens98_p_holm"] = holm_sens[idx]
        pair_records[pkey]["mcnemar_dis98_p_holm"] = holm_dis[idx]
        audit_out["paired_contrasts_15"][pkey] = pair_records[pkey]

    stat_json_path = out_dir / "stat_audit_v2_1.json"
    stat_json_path.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "paper1_statistical_audit_v2_1_manifest",
        "generated_at_utc": audit_out["generated_at_utc"],
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": stats.__dict__.get("__version__") or __import__("scipy").__version__,
            "scikit_learn": sklearn.__version__,
        },
        "config": {"seed": SEED, "n_boot": N_BOOT, "target_recall": 0.98, "alpha": 0.05},
        "inputs": input_records,
        "outputs": {
            "stat_audit_v2_1_json_sha256": sha256_file(stat_json_path),
        },
    }
    (out_dir / "statistical_audit_v2_1_input_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    log_lines = [
        "# Statistical Audit v2.1 Execution Log",
        "",
        f"- **Generated (UTC):** `{audit_out['generated_at_utc']}`",
        f"- **Command:** `python scripts/run_statistical_audit_v2_1.py`",
        f"- **Software:** Python `{manifest['software']['python']}`, SciPy `{manifest['software']['scipy']}`, NumPy `{manifest['software']['numpy']}`, pandas `{manifest['software']['pandas']}`, scikit-learn `{manifest['software']['scikit_learn']}`",
        f"- **Seed / Bootstrap Replicates:** `seed = {SEED}`, `B = {N_BOOT}`",
        f"- **Outputs:** `reports/paper1/statistical_audit_v2_1/stat_audit_v2_1.json` (`sha256: {manifest['outputs']['stat_audit_v2_1_json_sha256']}`)",
        "",
        "## Model Verification Summary",
        "| Model | TP/FN/TN/FP | Exact CP95 Sens (%) | Cond Spec 95% CI (%) | Nested Sens 95% CI (%) | Nested Dis 95% CI (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        r = audit_out["models"][m]
        cp = r["exact_cp95_sens"]
        cs = r["cond_cluster_boot_95ci"]["spec"]
        ns = r["nested_two_stage_boot_95ci"]["sens"]
        nd = r["nested_two_stage_boot_95ci"]["dis"]
        log_lines.append(
            f"| `{m}` | {r['tp']}/{r['fn']}/{r['tn']}/{r['fp']} | ({cp['ci95_low']*100:.2f}, {cp['ci95_high']*100:.2f}) "
            f"| ({cs['ci95_low']*100:.2f}, {cs['ci95_high']*100:.2f}) "
            f"| ({ns['ci95_low']*100:.2f}, {ns['ci95_high']*100:.2f}) "
            f"| ({nd['ci95_low']*100:.2f}, {nd['ci95_high']*100:.2f}) |"
        )
    (out_dir / "statistical_audit_v2_1_execution_log.md").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return audit_out


if __name__ == "__main__":
    out = run_audit()
    print("Completed statistical audit v2.1 cleanly.")
