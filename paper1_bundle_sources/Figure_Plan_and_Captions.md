# Paper 1 — Figure Plan, Placement, Captions, and Selection Guidance

**Governing thesis:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

**Working RSNA title:** *External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort.*

## Important production rule

These are data-derived Matplotlib figures, not image-generation illustrations. No watermark is added. The figures were reconstructed from the available Paper 1 dossier summary and should be regenerated from the locked machine-readable CSV/JSON prediction artifacts before final submission. The manuscript must use the same denominator, threshold, and model configuration names as the final locked results.

## Recommended six-figure main-paper plan

| Proposed main figure | File(s) | Placement | Narrative role | Recommendation |
|---|---|---|---|---|
| **Figure 1. Study design and cohort construction** | `Figure_01_Study_Workflow.png` + `Figure_02_NLBS_Cohort_Units.png` (combine as panels A/B) | Methods | Shows RSNA-only threshold selection, prediction locking, NLBS external testing, and exact NLBS linkage units. | Essential. The distinction between images, StudyUIDs, examinations, and clusters is particularly important. |
| **Figure 2. Cancer sensitivity versus correct noncancer dismissal** | `Figure_03_Sensitivity_vs_Specificity.png` | Results, primary NLBS benchmark | Directly answers the revised thesis. X-axis is specificity, i.e. correct noncancer dismissal; Y-axis is cancer sensitivity. Bubble size represents AUROC. | Essential. Do not replace specificity with overall dismissal. |
| **Figure 3. What is dismissed at the frozen threshold** | `Figure_11_Dismissal_Decomposition.png` | Results, primary NLBS benchmark | Separates correctly dismissed noncancer examinations (TN) from missed cancer examinations (FN). | Strong candidate. This makes the clinical trade-off concrete. |
| **Figure 4. Source-to-target performance comparison** | `Figure_05_Source_to_Target_Comparison.png` | Results | Compares RSNA out-of-fold source estimates with NLBS external results for sensitivity and AUROC. | Strong candidate. Clearly label the source values as OOF estimates. |
| **Figure 5. NLBS AUROC with 95% confidence intervals** | `Figure_10_AUROC_Forest.png` | Results | Shows discrimination with uncertainty rather than a ranking based only on point estimates. | Strong candidate. Use the same CI method described in Methods. |
| **Figure 6. Cross-cohort stress-test heatmap** | `Figure_07_Cross_Dataset_AUROC.png` + `Figure_08_Cross_Dataset_Sensitivity.png` (combine as panels A/B) | Results or Supplement | Shows the broader external stress tests while keeping NLBS screening separate from diagnostic and legacy-film cohorts. | Optional in main paper; supplementary may be safer if the primary NLBS story is crowded. |

The journal's six-figure maximum was recorded in the prior author-instructions audit. Confirm the current instructions at submission.

## Supplementary figure candidates

| Supplementary figure | File | Purpose | Caveat |
|---|---|---|---|
| S1. Six-model confusion matrices | `Figure_04_Confusion_Matrices.png` | Full TP/FN/FP/TN view at the RSNA-selected 98% threshold. | Counts are examination-level; report the clustered analysis separately. |
| S2. Original versus RSNA-fine-tuned specialists | `Figure_06_Training_Regime_Comparison.png` | GMIC and NYU training-regime comparison across AUROC, AUPRC, sensitivity, specificity, dismissal, and missed cancers. | Retrospective single-checkpoint comparisons, not controlled causal ablations. |
| S3. Secondary 95% versus primary 98% source thresholds | `Figure_09_Threshold_Comparison.png` | Shows operating-point sensitivity/dismissal changes. | A threshold sensitivity analysis; do not present it as an independent model. |
| S4. Original pretrained models (Experiment 2) | `Figure_12_Original_Pretrained_Models.png` | Threshold-independent AUROC/AUPRC comparison of GMIC, GLAM, NYU, and End2End. | No compatible original threshold was available; do not add thresholded metrics. |
| S5. Exploratory rank summary | `Figure_13_Exploratory_Rank_Summary_OPTIONAL.png` | Internal overview of point-estimate ranks. | **Not recommended for manuscript.** Raw metric ranks ignore uncertainty, clinical priorities, and metric dependence. |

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
**Figure 6. External-cohort discrimination and sensitivity at frozen RSNA 98% thresholds.** (A) AUROC. (B) Sensitivity. NLBS is the only external population-screening cohort; CMMD and LUMINA are diagnostic cohorts, IMDB is a tertiary-oncology/diagnostic cohort with limited negative follow-up, and MIAS is a legacy digitized-film stress test. Cohorts are not pooled.

## What must not be generated from aggregate summaries

The following require locked per-examination scores or additional metadata and are intentionally absent:

- ROC and precision-recall curves;
- calibration/reliability diagrams and ECE;
- score-distribution or threshold-shift density plots;
- patient-level UpSet/missed-cancer overlap plots;
- age, density, scanner, or site subgroup figures;
- Grad-CAM/saliency examples;
- reader-workload or prospective workflow figures.

Do not approximate these from aggregate tables. Retrieve the actual prediction and metadata artifacts first.
