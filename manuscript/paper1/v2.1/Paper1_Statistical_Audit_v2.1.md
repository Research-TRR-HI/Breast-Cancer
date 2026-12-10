# Paper 1 — Statistical Audit (v2.1)

**Reproducible Execution Script:** `scripts/run_statistical_audit_v2_1.py`  
**Automated Test Suite:** `tests/test_statistical_audit_v2_1.py` (`5/5` tests PASS, `0` warnings)  
**Machine-Readable Results:** `reports/paper1/statistical_audit_v2_1/stat_audit_v2_1.json` (`sha256: 7daa70f2937915609ab761a8334ab82cdb50295952bc76e1f2f4a6d01bc9d37d`)  
**Input SHA-256 Manifest:** `reports/paper1/statistical_audit_v2_1/statistical_audit_v2_1_input_manifest.json`  
**Execution Log:** `reports/paper1/statistical_audit_v2_1/statistical_audit_v2_1_execution_log.md`  
**Software Environment:** Python `3.12.10`, `SciPy 1.17.1`, `NumPy 2.5.3`, `pandas 2.3.3`, `scikit-learn 1.9.0`.

---

## 1. Exact Reproduction & Denominator Verification
- Recomputed frozen `tau_98` and `tau_95` thresholds from `reports/paper1/six_model_final/inputs/*_rsna.csv` (`N = 2,382` patients, `97` cancers) using `src/training/calibration.py:compute_target_recall_threshold`: all 6 primary models matched `six_model_summary.json` within `<1e-12`.
- Recomputed NLBS four-view confusion matrices (`TP`, `FN`, `TN`, `FP`) from `reports/paper1/six_model_final/locked_nlbs/*_locked_nlbs_predictions.csv` joined to `datasets/paper1/nlbs_4view_study_eligibility.csv` and `datasets/nlbs/exam_manifest.csv`: exact `N = 6,184` studies, `26,157` images, `5,868` `split_cluster_id` clusters, `151` cancers (`149` positive clusters), `6,033` noncancer studies, `0` crop fallbacks.
- Reconciled Exp 1 `gmic_rsna_finetuned` and `nyu_fourview_rsna_finetuned` full-cohort (`N = 6,359`) and cluster-collapsed (`N = 5,868`) confidence intervals and dismissal rates directly against `reports/paper1/expanded/exp1/*_nlbs_evaluation.json`.

## 2. Three Distinct Uncertainty Intervals (Not Interchangeable)
1. **Conditional Cluster Bootstrap 95% CIs (`B = 2,000`, `seed = 42`, resampling `5,868` NLBS clusters):** Conditioned on frozen source thresholds; added for Specificity and Overall Dismissal in Table 3 and Table S2.
2. **Exact Two-Sided Clopper-Pearson 95% Binomial CIs for Sensitivity:** Addresses zero-miss bootstrap degeneracy (`nyu_fourview_pretrained` `151/151`: exact 95% CI **`97.59%–100.00%`** rather than degenerate `[100.00%, 100.00%]`).
3. **Two-Stage Nested Cluster Bootstrap (`B = 2,000`, `seed = 42`):** Resamples `2,382` RSNA `val_calib` patients (`97` cancers) -> recomputes `tau_98*` via `compute_target_recall_threshold` (with zero NLBS label leakage) -> resamples `5,868` NLBS clusters -> evaluates sensitivity, specificity, and overall dismissal (Table S2). Demonstrates substantial variance from finite source calibration (`ce_b5` sensitivity `73.51%–98.73%`, `trust_b5` `64.73%–98.73%`, `gmic_pretrained` `89.37%–99.37%`, `nyu_fourview_pretrained` `96.18%–100.00%`).

## 3. Multiplicity Adjustment (Holm-Bonferroni Across 30 Tests in 2 Families)
- Independently reproduced all 30 exact McNemar tests (`scipy.stats.binomtest`) from locked paired predictions across the 15 primary model pairs (`Table S7`):
  - **Family 1 (`15` paired cancer-retention McNemar tests at `@98%`):** `ce_b5` vs `trust_b5` nominal `P = 0.00781` adjusts to **`P = 0.0739`** under Holm-Bonferroni; `ce_b5` vs `gmic_pretrained` (`P = 0.00739`) adjusts to **`P = 0.0739`**. Contrasts involving `trust_b5` vs `dinov2_rsna` (`P = 0.00106`), `resnet50_rsna` (`P = 0.00172`), `gmic_pretrained` (`P = 0.00029`), `nyu_fourview_pretrained` (`P = 3.58e-06`), and `ce_b5` vs `nyu_fourview_pretrained` (`P = 0.00079`) remain significant (`alpha = 0.05`).
  - **Family 2 (`15` paired overall-dismissal McNemar tests at `@98%`):** All 15 pairs remain `<1e-16` after Holm adjustment.
- Secondary cohorts (`Exp 1`, `Exp 2`, `Exp 3`) remain explicitly descriptive/exploratory without cross-cohort multiplicity claims.

## 4. Remaining Statistical Limitations
- Independent external biostatistician sign-off remains `[AUTHOR CONFIRMATION REQUIRED]`.
- Finite positive sample (`151` cancers in `149` clusters on NLBS; `97` source cancers in RSNA `val_calib`) precludes universal clinical safety guarantees.
