# Paper 1 — Statistical Audit (v2.2.1)

**Reproducible Execution Script:** `scripts/run_statistical_audit_v2_2_1.py`  
**Automated Test Suite:** `tests/test_statistical_audit_v2_2_1.py` (`6/6` tests PASS)  
**Machine-Readable Results:** `reports/paper1/statistical_audit_v2_2_1/stat_audit_v2_2_1.json` (`sha256: fbb07c2b6a20e3b4ff806e63b187ce051625ff5d53f1c50e77dd8ecbe4de3725`)  
**Input SHA-256 Manifest:** `reports/paper1/statistical_audit_v2_2_1/statistical_audit_v2_2_1_input_manifest.json`  
**Execution Log:** `reports/paper1/statistical_audit_v2_2_1/statistical_audit_v2_2_1_execution_log.md`  
**Software Environment:** Python `3.12.10`, `SciPy 1.17.1`, `NumPy 2.5.3`, `pandas 2.3.3`, `scikit-learn 1.9.0`.

---

## 1. Targeted Statistical Fixes Over `v2.2`
1. **Eliminated Literal Floating-Point `0.0` P-Value Underflow:** Replaced `scipy.stats.norm.sf(|Z|)` (which underflowed to `0.0` at `|Z| > 37.5` for `ce_b5 - nyu`, `trust_b5 - resnet50`, and `trust_b5 - nyu`) with log-domain `log_norm_two_sided_p(Z)` using `scipy.stats.norm.logsf(|Z|)` and exact log-domain Holm-Bonferroni adjustment (`holmadj_from_log10`). Stored exact `z_log10_p_raw` and `z_log10_p_holm` across all 15 pairs; displayed `<1e-300` where `log10_p_holm < -300` (`ce - nyu` `-332.01`, `trust - res` `-366.63`, `trust - nyu` `-443.45`).
2. **Resolved False Omission Rate vs Positive-Cluster Miss Confusion & Degenerate `FN = 0` Bootstrap Intervals:**
   - Clearly separated examination-level false omission rate (`FOR = FN / [TN + FN]`) and its conditional cluster bootstrap (`2,000` replicates) from exam-independent 99% Clopper-Pearson upper bounds AND from the separate cluster-level positive-cluster miss rate (`N = 149` positive clusters).
   - For `nyu_fourview_pretrained` (`0/120` missed exams), zero observed false negatives make every cluster-bootstrap replicate `0.00%`; `v2.2.1` suppresses any degenerate `(0.00, 0.00)` bootstrap CI (`ci95_low = None`, disclosed in text and Table S2), retains the exam-independent CP99 bound (`3.76%` of `120` dismissed exams), and separately reports the positive-cluster miss CP99 upper bound (`0/149`, upper bound **`3.04%`**).
3. **Qualified Within-Cluster Sign-Flip Permutation Assumptions (`N = 149` Clusters):**
   - Explicitly stated `H0` (`sum_c S_c` symmetric about zero under cluster independence and within-cluster sign symmetry of discordant positive-cluster differences `S_c = sum_{i in c} (d_{A,i} - d_{B,i})`) rather than claiming assumption-free randomization optimality. Confirmed that both two-cancer clusters (`nlbs_cluster_4306`, `nlbs_cluster_4433`) are concordant across all 15 primary pairs (`S_c in {-1, 0, +1}`).
4. **Validated Obuchowski-Family Cluster-Adjusted Paired Z Test (`N = 5,868` Clusters):**
   - Formalized as a ratio variance estimator for clustered correlated proportions following Obuchowski (1998, Ref 30): under cluster independence and finite variance (`sum_c S_c^2`), design effects (`DEFF = sum_c S_c^2 / n_disc_exams`) of **`1.016–1.124`** directly quantify variance inflation across all `5,868` clusters (without applying naive finite-population shrinkage to the target screening superpopulation). With `n_disc >= 295` clusters across every pair, normal approximation is strongly supported.
5. **Corrected Reporting of `50,000`-Replicate Monte Carlo Permutation Ceiling:**
   - All `15` unadjusted Monte Carlo dismissal checks hit the minimum plus-one ceiling `1 / 50,001 = 0.0000199996`, reported strictly as **`P <= 0.00002`** (unadjusted resolution floor, clearly separated from log-domain Holm-adjusted `Z` p-values and not cited as validation of `Z`-test symmetry assumptions).
6. **Preserved Verified `v2.2` Audit Foundations:**
   - Exact reproduction (`<1e-12`) of `six_model_summary.json` frozen thresholds, confusion matrices, AUROCs, AUPRCs, shared paired cluster-bootstrap CIs (`B = 2,000`, `seed = 42`), descriptive `KS D` diagnostics (naive `KS P` omitted), `149`-cluster sensitivity (including `Exp 1`: `gmic_rsna_finetuned` `143/149 [95.97%]`, cluster-miss CP99 UB **`9.50%`**; `nyu_fourview_rsna_finetuned` `144/149 [96.64%]`, cluster-miss CP99 UB **`8.56%`**), and zero-leakage two-stage nested bootstrap.

## 2. Independent Verification & Remaining Review Item
- All `6/6` automated unit and end-to-end deterministic checks in `tests/test_statistical_audit_v2_2_1.py` passed (`OK`).
- Independent external biostatistician sign-off remains `[AUTHOR CONFIRMATION REQUIRED]`.
