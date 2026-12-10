# Paper 1 — Statistical Audit (v2.2)

**Reproducible Execution Script:** `scripts/run_statistical_audit_v2_2.py`  
**Automated Test Suite:** `tests/test_statistical_audit_v2_2.py` (`5/5` tests PASS)  
**Machine-Readable Results:** `reports/paper1/statistical_audit_v2_2/stat_audit_v2_2.json` (`sha256: bfdb85078b5338f4ddf248c515fb9657d818099a7b1987edb60820a8773e58e9`)  
**Input SHA-256 Manifest:** `reports/paper1/statistical_audit_v2_2/statistical_audit_v2_2_input_manifest.json`  
**Execution Log:** `reports/paper1/statistical_audit_v2_2/statistical_audit_v2_2_execution_log.md`  
**Software Environment:** Python `3.12.10`, `SciPy 1.17.1`, `NumPy 2.5.3`, `pandas 2.3.3`, `scikit-learn 1.9.0`.

---

## 1. Resolution of `v2.1` Cluster-Correlated Inference Flaws
In `v2.1`, paired model comparisons used examination-level exact McNemar tests and two-sample KS `P` values that assumed independence across `6,184` NLBS examinations (`151` cancers). Actually, those examinations sit inside `5,868` `split_cluster_id` clusters (`5,569` size-1, `298` size-2, and `1` size-19 cluster; `149` positive clusters including `2` two-cancer clusters `nlbs_cluster_4306` and `nlbs_cluster_4433`). On overall dismissal across all `5,868` clusters, intra-cluster correlation produces paired design effects (`DEFF = sum(S_c^2) / n_disc_exams`) of **`1.016` to `1.124`**, confirming naive examination-level variance understated standard errors by up to `12.4%`.

## 2. Validated Cluster-Aware Procedures in `v2.2`
1. **Examination-Level Primary Estimands Preserved (`N = 6,184`):** Exact confusion matrices, `AUROC`, `AUPRC`, `Sensitivity`, `Specificity`, `Overall Dismissal`, `FOR`, and one-sided 99% Clopper-Pearson upper bounds reproduced to `<1e-12` vs locked `six_model_summary.json`.
2. **Paired Cluster Bootstrap (`B = 2,000`, `seed = 42`, resampling `5,868` clusters):** Computed jointly across all 6 primary models so every endpoint (`ΔAUROC`, `ΔSensitivity`, `ΔSpecificity`, `ΔOverall Dismissal`) carries cluster-robust 95% CIs paired with exact observed point differences (`+0.0049` AUROC / `+5.30 pp` sensitivity for `ce_b5 - trust_b5`; `+0.0617` AUROC / `-2.65 pp` sensitivity for `gmic_pretrained - nyu_fourview_pretrained`).
3. **Cluster-Aware Paired Hypothesis Tests Across Both 15-Pair Families:**
   - **Family 1 — Cancer Retention (`15` pairs):** Exact within-cluster sign-flip randomization via dynamic programming across `149` positive clusters (`Holm-Bonferroni` adjusted across 15 pairs). Because the `2` multi-cancer clusters were concordant across all pairs, `ce_b5 - trust_b5` yields `8 vs 0` discordant positive clusters (`nominal P = 0.00781`, **`Holm P = 0.0739`**), while contrasts of `trust_b5` vs `dinov2_rsna` (`Holm P = 0.00106`), `resnet50_rsna` (`0.00172`), `gmic_pretrained` (`0.00029`), and `nyu_fourview_pretrained` (`3.58e-06`), plus `ce_b5 - nyu_fourview_pretrained` (`0.00079`), remain significant (`alpha = 0.05`).
   - **Family 2 — Overall Dismissal (`15` pairs):** Cluster-adjusted paired `Z` test (`Z_cl = sum_c S_c / sqrt(sum_c S_c^2)`, `|Z_cl| = 8.89–45.16`, all `Holm P <= 2.21e-19`), independently corroborated by `50,000`-replicate within-cluster sign-flip Monte Carlo permutations (`seed = 42`, all `15` `P_perm = 0.00002`).
4. **Cluster-Level Sensitivity Analysis (`149` Positive Clusters, All-Retained Rule):** Under the explicit rule requiring *every* cancer-positive exam in a positive cluster retained, `nyu_fourview_pretrained` achieved **`149/149` (`100.00%`; exact CP95 `97.55%–100.00%`)**, `dinov2_rsna` **`146/149` (`97.99%`)**, `gmic_pretrained` & `resnet50_rsna` **`145/149` (`97.32%`)**, `ce_b5` **`134/149` (`89.93%`)**, `trust_b5` **`126/149` (`84.56%`)**, `gmic_rsna_finetuned` **`143/149` (`95.97%`)**, and `nyu_fourview_rsna_finetuned` **`144/149` (`96.64%`)**. Connected clusters are explicitly not equated with verified independent patients.
5. **Descriptive Score-Shift KS Audit:** Median shifts and two-sample `KS D` statistics are presented purely descriptively; all invalid naive `KS P` values were removed.
6. **Two-Stage Nested Cluster Bootstrap (`B = 2,000`, `seed = 42`):** Preserved with automated zero-target-label-leakage testing (`test_zero_target_label_leakage_in_nested_bootstrap`).

## 3. Remaining Statistical Review Item
- Independent external biostatistician sign-off remains `[AUTHOR CONFIRMATION REQUIRED]`.
