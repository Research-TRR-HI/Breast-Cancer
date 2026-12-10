# Paper 1 — Statistical Audit (v2)

**Audit Scope:** Zero-cost biostatistical verification executed strictly on locked machine-readable inputs (`reports/paper1/six_model_final/` and `datasets/`), leaving all experimental locks untouched.  
**Software Environment:** Python `3.12.10`, `SciPy 1.17.1`, `NumPy 2.5.3`, `pandas 2.3.3`, `scikit-learn 1.9.0`.  
**Bootstrap Seed & Replicates:** `seed = 42`, `B = 2,000`.

---

## 1. Exact Reproduction & Denominator Verification
- Recomputed frozen `tau_98` thresholds from `reports/paper1/six_model_final/inputs/*_rsna.csv` (`N = 2,382` patients, `97` cancers) using `src/training/calibration.py:compute_target_recall_threshold`: all 6 models matched `six_model_summary.json` within `<1e-12`.
- Recomputed NLBS four-view confusion matrices (`TP`, `FN`, `TN`, `FP`) from `reports/paper1/six_model_final/locked_nlbs/*_locked_nlbs_predictions.csv` joined to `datasets/paper1/nlbs_4view_study_eligibility.csv` and `datasets/nlbs/exam_manifest.csv`: exact `N = 6,184` studies, `5,868` `split_cluster_id` clusters, `151` cancers (`149` positive clusters), `6,033` noncancer studies. Zero discrepancies.

## 2. Conditional vs. Exact Binomial vs. Two-Stage Nested Bootstrap
1. **Degenerate Bootstrap Interval Fix:** Conditional cluster bootstrap for `nyu_fourview_pretrained` sensitivity (`151/151`) produces `[100.00%, 100.00%]` because zero false negatives appear in the sample. Exact two-sided Clopper-Pearson binomial 95% CI on `151/151` is **`[97.59%, 100.00%]`** (Table S2).
2. **Conditional CIs for Specificity & Overall Dismissal:** Added 2,000-replicate cluster bootstrap 95% CIs for both Specificity and Overall Dismissal to Table 3 and Table S2.
3. **Source-Threshold Estimation Uncertainty (Two-Stage Nested Bootstrap):** Resampling `2,382` RSNA `val_calib` patients -> recomputing `tau_98*` -> resampling `5,868` NLBS clusters (`B = 2,000`) demonstrates substantial sensitivity and dismissal variance from finite source calibration (`97` cancers):
   - `ce_b5`: nested sensitivity 95% CI **`(73.51%, 98.73%)`**, overall dismissal **`(15.08%, 56.42%)`**
   - `trust_b5`: nested sensitivity 95% CI **`(64.73%, 98.73%)`**, overall dismissal **`(14.09%, 65.58%)`**
   - `dinov2_rsna`: nested sensitivity 95% CI **`(90.19%, 100.00%)`**, overall dismissal **`(6.72%, 24.05%)`**
   - `resnet50_rsna`: nested sensitivity 95% CI **`(82.16%, 99.35%)`**, overall dismissal **`(4.60%, 20.81%)`**
   - `gmic_pretrained`: nested sensitivity 95% CI **`(89.37%, 99.37%)`**, overall dismissal **`(12.28%, 52.68%)`**
   - `nyu_fourview_pretrained`: nested sensitivity 95% CI **`(96.18%, 100.00%)`**, overall dismissal **`(1.59%, 21.94%)`**

## 3. Multiplicity Adjustment (Holm-Bonferroni Across 15 Primary Pairs)
- Family 1 (`15` pairwise McNemar cancer-retention tests at `@98%`): `ce_b5` vs `trust_b5` nominal `P = 0.0078` adjusts to **`P = 0.0739`** under Holm-Bonferroni; `ce_b5` vs `gmic_pretrained` (`P = 0.00739`) adjusts to **`P = 0.0739`**. Contrasts involving `trust_b5` vs `dinov2_rsna` (`P = 0.00106`), `resnet50_rsna` (`P = 0.00172`), `gmic_pretrained` (`P = 0.00029`), `nyu_fourview_pretrained` (`P = 3.58e-06`), and `ce_b5` vs `nyu_fourview_pretrained` (`P = 0.00079`) remain statistically significant at `alpha = 0.05` after Holm correction.
- Family 2 (`15` pairwise McNemar overall-dismissal tests at `@98%`): all 15 pairs remain `<1e-16` after Holm adjustment.
- Secondary cohorts (`Exp 1`, `Exp 2`, `Exp 3`) remain explicitly descriptive/exploratory without pooled cross-cohort hypothesis tests.

## 4. Remaining Statistical Limitations
- Independent external biostatistician sign-off remains `[AUTHOR CONFIRMATION REQUIRED]`.
- Finite sample of `151` cancers (`149` clusters) on NLBS precludes universal clinical safety guarantees.
