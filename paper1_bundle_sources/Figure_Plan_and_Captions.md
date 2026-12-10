# Paper 1 — Figure Plan, Placement, Captions, and Selection Guidance

**Governing thesis:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

**Working RSNA title:** *External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort.*

## Important production rule

These are data-derived Matplotlib figures, not image-generation illustrations. No watermark is added. All figures and summary CSVs are generated **directly from the locked machine-readable JSON reports** under `reports/paper1/` by `generate_figures.py` (with strict denominator, confusion-matrix, and 95% CI assertions) and `generate_composites.py`, with full SHA-256 provenance recorded in `Data/figure_provenance.json`. The manuscript must use the same denominator, threshold, and model configuration names as the final locked results.

## Directory layout

- `Figures/Main/` — Main manuscript figures and two-panel composites (`Figure_01_Study_Design_and_Cohort_Flow_Composite.png`, `Figure_06_Cross_Cohort_Heatmaps_Composite.png`, plus individual panels).
- `Figures/Supplementary/` — Supplementary figures (`Figure_04`, `Figure_S2`, `Figure_09`, `Figure_12`, `Figure_S5`, `Figure_S6`).
- `Figures/Internal/` — Internal review contact sheet (`Figure_Contact_Sheet.png`).
- `Data/` — Regenerated audited CSVs (`primary_nlbs_metrics.csv`, `cross_dataset_metrics.csv`, `training_regime_comparison.csv`, `original_pretrained_experiment2.csv`) and `figure_provenance.json`.
- `old_trash/Figure_13_Exploratory_Rank_Summary_OPTIONAL.png` — Retired exploratory rank summary (excluded from manuscript).

## Recommended six-figure main-paper plan

| Proposed main figure | File(s) | Placement | Narrative role | Recommendation |
|---|---|---|---|---|
| **Figure 1. Study design and cohort construction** | `Figures/Main/Figure_01_Study_Design_and_Cohort_Flow_Composite.png` (from `Figure_01_Study_Workflow.png` + `Figure_02_NLBS_Cohort_Units.png`) | Methods | Shows RSNA-only threshold selection, Stratum A vs Stratum B vs post-hoc Exp 1/2/3 disclosure, SHA-256 prediction locking, NLBS external testing, and exact NLBS linkage units. | Essential. The distinction between images, StudyUIDs, examinations, and clusters is particularly important. |
| **Figure 2. Cancer sensitivity versus correct noncancer dismissal** | `Figures/Main/Figure_03_Sensitivity_vs_Specificity.png` | Results, primary NLBS benchmark | Directly answers the revised thesis. X-axis is specificity (`TN / 6,033`), i.e. correct noncancer dismissal; Y-axis is cancer sensitivity (`TP / 151`). Bubble size represents AUROC. | Essential. Do not replace specificity with overall dismissal. |
| **Figure 3. What is dismissed at the frozen threshold** | `Figures/Main/Figure_11_Dismissal_Decomposition.png` | Results, primary NLBS benchmark | Separates correctly dismissed noncancer examinations (TN) from missed cancer examinations (FN). | Strong candidate. This makes the clinical trade-off concrete. |
| **Figure 4. Source-to-target performance comparison** | `Figures/Main/Figure_05_Source_to_Target_Comparison.png` | Results | Compares RSNA 2-fold out-of-fold source estimates (`N = 2,382`; 97 positive) with NLBS external results (`N = 6,184`; 151 positive) for sensitivity and AUROC. | Strong candidate. Clearly label the source values as OOF estimates. |
| **Figure 5. NLBS AUROC with 95% confidence intervals** | `Figures/Main/Figure_10_AUROC_Forest.png` | Results | Shows discrimination with bootstrap 95% CIs rather than a ranking based only on point estimates. | Strong candidate. Use the same CI method described in Methods. |
| **Figure 6. Cross-cohort stress-test heatmap** | `Figures/Main/Figure_06_Cross_Cohort_Heatmaps_Composite.png` (from `Figure_07_Cross_Dataset_AUROC.png` + `Figure_08_Cross_Dataset_Sensitivity.png`) | Results or Supplement | Shows the broader external stress tests while keeping NLBS screening separate from diagnostic (CMMD, LUMINA), tertiary oncology (IMDB), and legacy-film (MIAS) cohorts, with unavailable combinations marked `N/A`. | Optional in main paper; supplementary may be safer if the primary NLBS story is crowded. |

The journal's six-figure maximum was recorded in the prior author-instructions audit. Confirm the current instructions at submission.

## Supplementary figure candidates

| Supplementary figure | File | Purpose | Caveat |
|---|---|---|---|
| S1. Six-model confusion matrices | `Figures/Supplementary/Figure_04_Confusion_Matrices.png` | Full TP/FN/FP/TN view at the RSNA-selected 98% threshold (`N = 6,184`; 151 positive). | Counts are examination-level; report the clustered analysis separately. |
| S2. Original versus RSNA-fine-tuned specialists | `Figures/Supplementary/Figure_S2_Training_Regime_Comparison.png` | GMIC and NYU Exp 1 training-regime comparison across AUROC, AUPRC, sensitivity, specificity, dismissal, and missed cancers. | Retrospective single-checkpoint comparisons, not controlled causal ablations. |
| S3. Secondary 95% versus primary 98% source thresholds | `Figures/Supplementary/Figure_09_Threshold_Comparison.png` | Shows operating-point sensitivity/dismissal changes. | A threshold sensitivity analysis; do not present it as an independent model. |
| S4. Original pretrained models (Experiment 2, Category C) | `Figures/Supplementary/Figure_12_Original_Pretrained_Models.png` | Threshold-independent AUROC/AUPRC comparison of GMIC, GLAM, NYU, and End2End. | No compatible original threshold was available; do not add thresholded metrics. |
| S5. Missed-cancer overlap at frozen 98% thresholds | `Figures/Supplementary/Figure_S5_Missed_Cancer_Overlap.png` | Pairwise Jaccard similarity and UpSet-style intersection counts of missed cancers across the 6 primary models (`151` cancers total). | Examination-level overlap; reflects model-specific errors at frozen RSNA 98% thresholds. |
| S6. Score distribution shift diagnostics | `Figures/Supplementary/Figure_S6_Score_Shift_Diagnostics.png` | Class-wise median score shifts (`NLBS - RSNA`) and two-sample KS statistics quantifying domain shift. | Summarizes shift magnitude via quantiles and KS statistics; full density curves require per-exam scores. |
| *(Retired)* Exploratory rank summary | `old_trash/Figure_13_Exploratory_Rank_Summary_OPTIONAL.png` | Retired internal overview of point-estimate ranks. | **Excluded from manuscript.** Raw metric ranks ignore uncertainty, clinical priorities, and metric dependence. |

## Suggested captions

### Figure 1 (two panels)
**Figure 1. Study design and NLBS cohort construction.** (A) Mammography AI configurations were trained or obtained as specified, and model-specific thresholds targeting 98% and 95% sensitivity were selected using RSNA source labels only. Predictions were locked before NLBS outcome joining. Target cancer labels were not used for model training, checkpoint selection, or threshold calibration. (B) NLBS record linkage distinguishes DICOM images, StudyInstanceUIDs, connected patient-like clusters, and matched four-view examination units. The primary cohort comprised 6,184 examination units from 5,868 clusters, including 151 cancer-positive examinations (149 positive clusters).

### Figure 2
**Figure 2. Cancer sensitivity versus correct noncancer dismissal on the NLBS four-view cohort at frozen RSNA 98% sensitivity thresholds.** Each point represents one model configuration. The horizontal dashed line marks 98% observed target sensitivity. The x-axis is specificity, representing the proportion of noncancer-labelled examinations correctly dismissed; it is not the overall dismissal rate. Bubble size represents AUROC.

### Figure 3
**Figure 3. Composition of examinations falling below each model's frozen RSNA 98% threshold.** Bars separate noncancer-labelled examinations correctly dismissed (true negatives) from cancer-positive examinations incorrectly dismissed (false negatives). Total bar length is the overall number of examinations dismissed by the model.

### Figure 4
**Figure 4. Source-to-target comparison of model sensitivity and discrimination.** RSNA out-of-fold source estimates are compared descriptively with external NLBS results. Source and target values are not a prospective validation pair; the target thresholds were selected on RSNA and frozen before NLBS outcome evaluation.

### Figure 5
**Figure 5. AUROC for the six primary model configurations on NLBS, with 95% confidence intervals.** The dashed vertical line indicates chance-level discrimination. AUROC does not by itself establish preservation of a high-sensitivity operating point or useful noncancer dismissal.

### Figure 6
**Figure 6. External-cohort discrimination and sensitivity at frozen RSNA 98% thresholds.** (A) AUROC. (B) Sensitivity. NLBS (`N = 6,184`) is the only external population-screening cohort; CMMD (`N = 826` common 4-view) and LUMINA (`N = 468`) are diagnostic cohorts, IMDB (`N = 223` strict r2) is a tertiary-oncology/diagnostic cohort with limited negative follow-up, and MIAS (`N = 161`) is a legacy digitized-film stress test. Unavailable model/cohort combinations (NYU 4-view on LUMINA and MIAS) are marked `N/A`. Cohorts are not pooled.

### Supplementary Figure S5
**Figure S5. Missed-cancer overlap across the six primary models at frozen RSNA 98% thresholds (`N = 151` cancer-positive examinations).** (Left) Pairwise Jaccard similarity of missed cancers. (Right) Intersection counts across model combinations; 121/151 cancer-positive examinations were missed by none of the six models.

### Supplementary Figure S6
**Figure S6. Score distribution shift diagnostics comparing NLBS external (`N = 6,184`) against RSNA source OOF (`N = 2,382`).** (Left) Class-wise median score shift (`NLBS - RSNA`) for noncancer and cancer examinations. (Right) Two-sample Kolmogorov-Smirnov (KS) statistics quantifying distribution shift magnitude.

## What must not be generated from aggregate summaries

The following require locked per-examination scores or additional metadata and are intentionally absent:

- ROC and precision-recall curves;
- calibration/reliability diagrams and ECE;
- full score-distribution density curves (only quantile shifts and KS statistics from `six_model_summary.json` are plotted in Figure S6);
- age, density, scanner, or site subgroup figures;
- Grad-CAM/saliency examples;
- reader-workload or prospective workflow figures.

Do not approximate these from aggregate tables. Retrieve the actual prediction and metadata artifacts first.
