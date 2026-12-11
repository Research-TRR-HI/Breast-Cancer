# Paper 1 — Methodological Rigor & Cross-Section Traceability Audit (`v2.2.2`)

**Baseline:** `manuscript/paper1/v2.2.1/`  
**Target:** `manuscript/paper1/v2.2.2/`

---

## 1. Source-Code & Calibration Verification

1. **Exact Calibration Rule (`src/training/calibration.py`, lines 113–153):**  
   - Confirmed exact threshold selection: `scores_sorted = np.sort(pos)`, `min_retained = int(np.ceil(float(target_recall) * float(n_pos) - 1e-12))`, `k_max_missed = n_pos - min_retained`, `tau = float(scores_sorted[k_max_missed])`, retaining `score >= tau` and dismissing `score < tau`.
   - Zero-based index correction applied cleanly in Main Text Methods & Supplement S2: for `C = 97` RSNA `val_calib` cancers targeting `r = 0.98`, `k_max_missed = 97 - ceil(0.98 * 97) = 1` (the **second smallest** positive score, not the smallest).
2. **Code-to-Table Alignment Corrections (Audit B Resolutions):**  
   - **Mammo-CLIP (`ce_b5`, `trust_b5`):** Verified frozen UPMC Mammo-CLIP EfficientNet-B5 encoder, linear classifier head trained for fixed **20 epochs** (`lr = 3e-5`) without `train_calib` early stopping, and `trust_b5` composite loss (`BCE + Focal + Dismissal`, `m = 0.10`). Updated Table 2, Methods, Discussion limitations, and Supplement S1.
   - **Half-Precision (`FP16`) Replay Check:** Recorded Stage B FP16 replay check (`0.096191` vs `0.096193` and `0.179565` vs `0.179548`, delta <= 0.00002) with **zero NLBS 4-view triage changes** in Methods and Supplement Table S1.
   - **`glam_pretrained` Input Specification:** Corrected Table 2 and Supplement S1 from `1152x896` to **`2944x1920` uint16 GMIC-pipeline PNG + per-image z-score**.
   - **NLBS Vendor & Image Counts:** Verified from `datasets/nlbs/manifest.csv`: **6,181/6,184 (99.95%) GE Medical Systems** and **3/6,184 (0.05%) Siemens** in the four-view cohort (`6,354` GE / `5` Siemens full cohort); explicitly integrated into Methods, Discussion limitations, and Table 1 note.

---

## 2. Explicit `Methods <-> Results <-> Tables` Traceability Crosswalk

| Scientific Component | Methods Location | Results / Prose Traceability | Primary & Supplementary Table Crosswalk |
|---|---|---|---|
| RSNA 3-way split & `val_calib` (`2,382`; `97` pos) | Methods §Datasets (`54,706` images; `8,339 / 1,192 / 2,382`) | Results §Cohort Characteristics & Source Calibration (2-fold OOF `0.6302–0.8570`, all 8 frozen `98%` cutoffs) | `Table 1` (Cohort); `Table S1` (2-fold OOF + both `98%` & `95%` thresholds) |
| NLBS linkage, `5,997` folders -> `6,359` studies -> `6,184` 4-view -> `5,868` clusters | Methods §Datasets (`71` shared StudyUID merges, `26,157` assoc / `24,736` canon) | Results §Primary Six-Model NLBS Evaluation + full-cohort (`6,359`) & cluster-collapsed (`5,868`) checks | `Table 1` (`NLBS Full` vs `NLBS 4-View`); `Table S3` (`N=6,359` & `N=5,868`) |
| Preprocessing divergence & exam-level alignment | Methods §Models (`1520x912`, `518x518`, `854x512`, `2944x1920`, `2677x1942/2974x1748` w/ `10` TTA) | Limitations paragraph 2 (explicit coupling of architecture + `26,157` vs `24,736` inputs) | `Table 2` + `Supplement S1` |
| Conditional vs Nested Bootstrap vs Binomial CIs | Methods §Statistical Analysis (`2,000` cluster rep, nested cutoff variance, CP99 bounds) | Results §Primary Evaluation (exact `151/151` degenerate interval, `149` cluster sens & upper bounds, nested bounds) | `Table 3` + `Table S2` |
| Cluster-aware paired contrasts (15 pairs, Holm) | Methods §Statistical Analysis (`149`-cluster sign-flip; `5,868`-cluster Obuchowski Z, log10 Holm, `50k` perm) | Results §Cross-model paired contrasts (`ce_b5` vs `trust_b5`, `gmic` vs `ce_b5`/`nyu`, unadjusted CI vs Holm P = `0.074` note) | `Table 4 Panel B` + `Table S7` (complete 15x2 matrix) |
| Category C thresholdless pretrained benchmarks | Methods §Models (Expt 2: `glam_pretrained`, `end2end_cbis_ddsm` without cutoffs) | Results §Threshold-independent pretrained comparisons (`+0.3249`, `+0.2714`, `+0.2633`) | `Table 4 Panel C` + `Table S4` |
| External non-screening stress tests (CMMD, LUMINA, IMDB, MIAS) | Methods §Datasets (dates, labels, IMDB A/B + `r1`/`r2`, `582` suffix overlap, MIAS 0 CC) | Results §Secondary External Stress Tests (`0.7059`, `0.7426`, `0.5035–0.5515`, `7.69%–15.38%`) | `Table 1` + `Table S5` (ALL `CMMD 4V`, ALL `CMMD Full N=1,775`, ALL `LUMINA`) + `Table S6` (ALL `IMDB A r1/r2/r1+r2`, `IMDB B r1/r2/r1+r2`, `MIAS`) |

---

## 3. Methodological Limitations Explicitly Documented (No Inflation)

- Post-hoc expansion after November 20 and November 24, 2026 outcome inspections (mitigated via SHA-256 pre-join locks and RSNA-only thresholds, disclosed as non-preregistered).
- No prospective human-reader comparison, consensus reading, workflow timing, or cost-utility study.
- Pending local secondary-analysis IRB determination (`[AUTHOR CONFIRMATION REQUIRED]`, separated from NLBS `HREB #2025.020`).
- Single-seed RSNA training (`seed 42`), frozen Mammo-CLIP fixed epoch 20 stopping, single-checkpoint NYU Four-View (`26`), excluded TRUST 20% target recalibration (`12`), and 99.95% GE vendor skew on NLBS (`6,181/6,184`).
