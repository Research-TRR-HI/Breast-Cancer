# Paper 1 — Final Research Dossier
## Source-Frozen External Evaluation of Mammography AI for High-Sensitivity Triage

**Repository:** https://github.com/Research-TRR-HI/Breast-Cancer  
**Audit date:** 26 November 2026  
**Latest main commit audited:** `06459ad`  
**Study status:** Computational experiments complete; final statistical audit, adversarial novelty review and manuscript preparation remain.  
**Study type:** Retrospective, multi-model external evaluation. No new algorithm is proposed.

> This document consolidates repository protocols, locked results, dataset audits, model provenance and research interpretation. It distinguishes observed results from interpretation and claims requiring further verification. It is a research handoff, not a claim of clinical safety or Q1 acceptance.

---

# 1. Repository audit and source of truth

The GitHub main history was paginated and reviewed: **783 commits across eight pages**, spanning 18–26 November 2026. The latest commit at the audit was `06459ad`.

Key milestones:

| Commit | Milestone |
|---|---|
| `bad3689` | Original six-model benchmark |
| `9537fee` | Expanded three-experiment Phase 1/readiness work |
| `c118322` | Three main Phase 2 experiments integrated |
| `6f9d1f5` | IMDB scientific-resolution plan |
| `ebc4e90` | IMDB/MIAS dataset audit and integration |
| `06459ad` | Six-model IMDB and five-model MIAS results pushed |

Full history: https://github.com/Research-TRR-HI/Breast-Cancer/commits/main/

Authoritative records consulted:

- `memory/index.md`, `memory/purpose.md`, `memory/state.md`, `memory/history.md`, `memory/personality.md`
- `Paper1_External_Validation_Research_Context.md`
- `studies/paper1/protocol_v1.md`
- `studies/paper1/model_manifest.yaml`
- `studies/paper1/analysis_plan.md`
- `studies/paper1/specialist_finetuning_protocol_v1.md`
- `studies/paper1/expanded_three_experiment_protocol_v1.md`
- `reports/paper1/six_model_final/six_model_summary.{md,json}`
- `reports/paper1/expanded/exp1/`
- `reports/paper1/expanded/exp2/exp2_summary.{md,json}`
- `reports/paper1/expanded/exp3/eval/exp3_summary.{md,json}`
- `reports/paper1/expanded/exp3/imdb_mias/`
- `reports/stage_b/`, `reports/stage_c/`
- `research_logs/2026-11-25_paper1_expanded_phase2_execution_complete.md`
- `research_logs/2026-11-26_paper1_exp3_imdb_mias_expansion.md`

**Source-of-truth rule:** machine-readable JSON, locked CSVs, manifests and checkpoint hashes take precedence over rounded narrative tables. The manuscript team must regenerate final tables from those artifacts before submission.

**Known stale-memory issue:** `memory/state.md` was updated to mark IMDB complete, but an older blocker line still says manual IMDB download is pending. Update this stale line before the next repository freeze.

---

# 2. Executive summary

The study asks whether existing mammography AI configurations can preserve useful examination-level triage decisions when thresholds selected using a source dataset are transferred unchanged to external cohorts.

This is **screening mammography triage**, not autonomous cancer diagnosis. At a frozen threshold, an examination below the threshold is proposed for dismissal from the specified manual-review step; an examination at or above the threshold is retained for radiologist review.

The primary protocol selects model-specific thresholds using RSNA source labels to target empirical sensitivities of 98% (primary) and 95% (secondary). Thresholds are frozen before target-outcome evaluation. Target cancer labels are not used for model training, checkpoint selection, threshold selection or calibration in these source-frozen experiments.

The completed work has three principal experiments:

1. **Experiment 1 — Common RSNA supervision:** six configurations with RSNA cancer supervision, tested on the same Canadian NLBS four-view cohort.
2. **Experiment 2 — Original pretrained models:** eligible original mammography-pretrained models evaluated on NLBS without RSNA fine-tuning or target threshold selection. Only AUROC/AUPRC are reported because compatible original operating thresholds were not available.
3. **Experiment 3 — External cohorts:** RSNA-supervised models evaluated on NLBS, CMMD and LUMINA, then extended to IMDB and MIAS.

The central finding is a **sensitivity–specificity / review-burden trade-off**. Some models maintain high observed cancer sensitivity but retain nearly all non-cancer examinations for human review. Other models dismiss more examinations but miss more cancers. Model behaviour changes across clinical populations and image domains.

**NLBS is the only independent external population-screening cohort in this study.** CMMD and LUMINA are biopsy-enriched diagnostic cohorts; IMDB is a tertiary-oncology / diagnostic-opportunistic cohort with major negative-follow-up limitations; MIAS is a small legacy digitized-film stress test. These datasets must not be presented as four additional population-screening validations.

The work is an evaluation benchmark, not a new algorithm. Novelty and Q1 suitability remain unconfirmed. Closely related 2025–2026 studies already compare mammography models across datasets, and some overlap in model families and target datasets.

---

# 3. Recommended thesis and research questions

## 3.1 Recommended title

**Transportability of Source-Calibrated High-Sensitivity Triage in Mammography AI: A Multi-Model External Evaluation Across Screening and Diagnostic Cohorts**

Alternative: **Beyond AUROC: External Transportability of High-Sensitivity Mammography AI Triage Decisions**

## 3.2 Recommended thesis statement

We investigate whether existing mammography AI configurations can preserve case-level cancer sensitivity and meaningful non-cancer examination dismissal when operating thresholds calibrated exclusively on a source dataset are transferred unchanged to external populations. Across heterogeneous model families and external clinical and acquisition settings, we distinguish deterioration in cancer discrimination from shifts in score distributions and operating-point behaviour, quantify missed-cancer and non-cancer review burdens, and examine whether mammography-specific pretraining and subsequent RSNA supervision change these trade-offs.

## 3.3 Primary research question

When model-specific thresholds are selected using RSNA source labels to target 98% sensitivity (95% secondary) and then frozen, do existing mammography AI configurations preserve the intended combination of high cancer sensitivity and useful non-cancer dismissal on external cohorts without target cancer labels?

## 3.4 Secondary questions

1. Does strong AUROC necessarily translate into useful high-sensitivity screening triage?
2. Do models with high external sensitivity simply retain almost every examination for human review?
3. How do cancer-ranking performance and fixed-threshold sensitivity change separately across external cohorts?
4. Do different models miss the same cancer examinations, or are their errors complementary?
5. Does RSNA fine-tuning of pretrained GMIC and NYU change their sensitivity/dismissal trade-off?
6. Does model behaviour differ between routine screening, biopsy-enriched diagnostic cohorts, tertiary-oncology cohorts and legacy digitized-film images?
7. Which observed failures are compatible with score/threshold shift, and which are consistent with deterioration in cancer/non-cancer ranking?

## 3.5 Hypotheses (not conclusions)

- H1: RSNA-calibrated thresholds will not preserve intended sensitivity uniformly across external cohorts.
- H2: High cancer sensitivity may coexist with very low specificity and low non-cancer dismissal.
- H3: Direction and magnitude of score shifts will differ by model and target cohort.
- H4: Original mammography pretraining and subsequent RSNA supervision will affect GMIC and NYU differently.
- H5: Legacy screen-film images will present a substantial domain shift for models developed on modern FFDM.

These hypotheses must be evaluated against all observed results, including counterexamples.

---

# 4. Clinical task and metrics

## 4.1 Triage task

- Score below threshold: examination is proposed for dismissal from the specified manual-review step.
- Score at or above threshold: examination is retained for human/radiologist review.

The model is not making a definitive cancer diagnosis and is not independently clearing a patient from clinical care.

## 4.2 Metric definitions

| Metric | Definition |
|---|---|
| Sensitivity / triage recall | Cancer-positive examinations retained for review / all cancer-positive examinations |
| Missed cancers | Cancer-positive examinations below the threshold |
| Specificity | Non-cancer examinations correctly below threshold / all non-cancer examinations |
| False-positive rate | Non-cancer examinations retained for review / all non-cancer examinations |
| Dismissal rate | All examinations below threshold / all examinations; includes missed cancers |
| False omission rate (FOR) | Cancer-positive examinations among examinations below threshold |
| AUROC | Threshold-independent ranking discrimination |
| AUPRC | Precision-recall performance; strongly dependent on cancer prevalence |
| Missed cancers per 1,000 | Missed cancer-positive examinations scaled to 1,000 examinations |

A “false positive” here means a non-cancer examination retained for human review. It does **not** mean that the model diagnosed cancer.

Dismissal rate is not automatically a workload-reduction estimate. A clinical workload claim requires a defined workflow, representative sampling and appropriate reference outcomes. The reported FOR is a gross false-omission measure, not a net false-omission measure relative to radiologist decisions.

---

# 5. Study structure and experiment design

## 5.1 Original six-model benchmark

The original benchmark contains two provenance strata:

- RSNA-supervised: CE-only, TRUST-style, DINOv2 with RSNA-trained head, and ImageNet-initialized ResNet-50 fine-tuned on RSNA.
- Original mammography-pretrained: official GMIC and NYU Four-View weights, without additional RSNA fine-tuning in the primary configuration.

This is a heterogeneous model comparison, not an architecture-only controlled experiment.

## 5.2 Experiment 1 — Common RSNA supervision

To improve comparability, GMIC and NYU were subsequently fine-tuned using RSNA cancer supervision.

Six configurations:

1. CE-only.
2. TRUST-style.
3. DINOv2 RSNA.
4. ResNet-50 RSNA.
5. GMIC RSNA fine-tuned.
6. NYU Four-View RSNA fine-tuned.

All six were evaluated on the same NLBS common four-view cohort with model-specific frozen RSNA thresholds.

This improves comparability in source-label supervision but does not make training identical: pretraining, architecture, trainable parameters, loss and optimization differ.

The GMIC/NYU fine-tuning comparisons were added after earlier NLBS results had been inspected. They are retrospective supplementary comparisons, not prospectively preregistered confirmations.

## 5.3 Experiment 2 — Original pretrained models

Four eligible original mammography-pretrained models were evaluated on NLBS:

- GMIC pretrained.
- NYU Four-View pretrained.
- GLAM pretrained.
- End2End CBIS-DDSM pretrained.

No RSNA fine-tuning was applied. No target threshold was invented. No arbitrary 0.5 cutoff was used. Only AUROC/AUPRC are reported because compatible original operating thresholds were not established.

Excluded candidates:
- Petrini two-view EfficientNet-B3: blocked by upstream checkpoint problems.
- Faster R-CNN CAD: disqualified because usable weights/implementation were unavailable or incompatible with the required endpoint.

## 5.4 Experiment 3 — External datasets

Six RSNA-supervised configurations were evaluated on NLBS, CMMD and LUMINA, then on IMDB and MIAS where compatible.

NYU Four-View was excluded from MIAS because no CC views exist. NYU Four-View was also unavailable on LUMINA because the required four-view structure was missing; five models were evaluated there.

---

# 6. Datasets and clinical roles

| Dataset | Geography | Images | Cohort / unit | Role in this study |
|---|---|---:|---|---|
| RSNA | USA + Australia source sites | 54,706 | 11,913 patients/examinations | Source training and calibration |
| NLBS | Canada | 26,988 | 6,359 unique studies; 5,942 clusters | Primary external population-screening test |
| CMMD | China | 5,202 | 1,775 examinations/patients | Biopsy-enriched diagnostic test |
| LUMINA | Turkey | 1,824 | 468 examinations | Diagnostic / multi-vendor stress test |
| IMDB r1+r2 | India | 12,674 | 3,219 release-namespaced examinations | Tertiary oncology / diagnostic-opportunistic FFDM test |
| MIAS | UK | 322 | 161 bilateral MLO pairs | Legacy digitized-film exploratory test |

Five external target countries are represented: Canada, China, Turkey, India and the UK. RSNA source data additionally include USA and Australia. This does **not** mean five independent external screening populations: only NLBS is an external population-screening cohort.

## 6.1 RSNA source

- 54,706 images.
- 11,913 patients/examinations.
- 486 cancer-positive examinations in the processed cohort.

Patient-disjoint project split:

| Split | Patients | Images | Cancer-positive |
|---|---:|---:|---:|
| Train | 8,339 | 38,251 | 340 |
| Train calibration | 1,192 | 5,473 | 49 |
| Validation calibration | 2,382 | 10,982 | 97 |

The project uses two-fold patient-disjoint cross-fitting within val_calib for source-side out-of-fold estimates. The full val_calib cohort is used to select the final model-specific thresholds transferred to external data. These are different roles and must not be conflated.

## 6.2 NLBS Canada

Dataset descriptor: https://doi.org/10.1038/s41597-025-05866-0

Project audit:
- 26,988 images.
- 6,430 case-study records.
- 6,359 unique StudyInstanceUID examinations.
- 5,942 connected patient-like clusters.
- 151 cancer-positive examinations; 149 positive clusters.

Primary matched four-view cohort:
- 6,184 examinations.
- 151 positive, 6,033 non-cancer.
- 5,868 clusters; 149 positive clusters.

NLBS is the only cohort supporting the primary population-screening dismissal interpretation. The manuscript must clearly distinguish images, examinations and patient-like clusters.

## 6.3 CMMD China

- 5,202 images in the project download.
- 1,775 full examinations/patients.
- 1,310 cancer-positive cases in the full cohort.
- Common four-view subset: 826 examinations, 765 positive and 61 negative.

Biopsy-enriched diagnostic cohort. Its very high positive prevalence makes it inappropriate for population-screening workload claims.

Dataset descriptor: https://doi.org/10.1038/s41597-023-02025-1  
TCIA: https://www.cancerimagingarchive.net/collection/cmmd/

## 6.4 LUMINA Turkey

- 1,824 images.
- 468 examinations.
- 218 positive, 250 non-cancer in the project cohort.
- Diagnostic/pathology-enriched multi-vendor data.
- Five view-agnostic models evaluated; NYU Four-View excluded.

LUMINA is a diagnostic stress test, not routine population screening.

## 6.5 IMDB India

Official resource: https://ibdc.dbt.gov.in/ibia/studybrowse/  
Paper: https://doi.org/10.59275/j.melba.2026-bd61

| Release | Patients/exams | Images | Download size |
|---|---:|---:|---:|
| r1.0 | 583 | 3,577 | 62.24 GiB |
| r2.0 | 2,636 | 9,097 | 45.60 GiB |
| Total release-namespaced | 3,219 | 12,674 | 107.84 GiB |

All DICOMs were downloaded and integrity-verified. The audit identified Hologic Selenia Dimensions acquisition.

Modality:
- 7,865 FFDM images.
- 4,809 synthetic mammography (C-View) images.

Matched four-view FFDM cohort:
- 1,665 examinations / 6,660 images.
- r1: 304 examinations.
- r2: 1,361 examinations.
- 252 pathology-confirmed malignant.
- 32 pathology-confirmed benign.
- 1,379 non-cancer without adequate follow-up.
- 2 ambiguous.

**Identity limitation:** r1 IDs 0000–0582 and r2 IDs pt_001–pt_2636 produce 582 numeric-suffix collisions. Dates are neutralized and no stable cross-release patient hash, DOB or MRN is available. Zero StudyInstanceUID overlap does not prove no patient returned across releases. r1 and r2 are therefore primary separate analyses; combined results are secondary and must disclose possible unlinked repeats.

**Clinical-spectrum limitation:** r1 is dominated by prior-cancer follow-up and diagnostic indications; only 3.2% of r1 images were recorded as screening. IMDB is not an unselected population-screening cohort.

**Reference-standard limitation:** 1,379 negative examinations in the matched four-view FFDM cohort lack adequate follow-up in the exported metadata. Do not treat them as equally certain negatives.

Two analyses:
- Strict pathology-confirmed: r1 N=61 (60 malignant, 1 benign); r2 N=223 (192 malignant, 31 benign); combined N=284 (252 malignant, 32 benign). r1 specificity/AUROC is uninformative with one negative; r2 specificity is imprecise with 31 negatives. Combined is secondary due to unverified cross-release independence. No screening dismissal/FOR claim.
- Original-label exploratory: r1 N=304; r2 N=1,359; combined N=1,663 after excluding two ambiguous cases. Apparent specificity/FPR/below-threshold metrics are exploratory only, not validated specificity, NPV or screening dismissal.

## 6.6 MIAS UK

Official repository: https://doi.org/10.17863/CAM.105113

- 322 original PGM images.
- 161 bilateral MLO pairs.
- 52 malignant, 56 benign-only, 53 normal.
- Zero CC views.

The images are 8-bit digitized film, landscape-oriented and rotated 90 degrees upright for model input. NYU Four-View was hard-blocked. MIAS is a small legacy-film stress test, not a modern FFDM or representative UK screening cohort. Reference-standard provenance is limited.

---

# 7. Models and training provenance

## 7.1 Primary benchmark models

| Model | Architecture / initialization | Primary benchmark training provenance |
|---|---|---|
| CE-only | Mammo-CLIP EfficientNet-B5 | RSNA-supervised classifier/head |
| TRUST-style | Mammo-CLIP EfficientNet-B5 | Independent RSNA-trained TRUST-style implementation |
| GMIC pretrained | Global/local multiple-instance mammography model | Original mammography-pretrained weights; no RSNA fine-tuning in primary configuration |
| NYU Four-View pretrained | Four-view mammography CNN | Original NYU weights; no RSNA fine-tuning in primary configuration |
| DINOv2 RSNA | Frozen DINOv2 ViT-S/14 + new cancer head | Head trained on RSNA |
| ResNet-50 RSNA | ImageNet-initialized ResNet-50 | Fine-tuned on RSNA |

The primary six are heterogeneous and are not a perfectly controlled architecture-only comparison.

## 7.2 Common-RSNA-supervision variants

| Model | Source initialization | RSNA supervision |
|---|---|---|
| CE-only | Mammo-CLIP B5 | RSNA-trained binary classifier |
| TRUST-style | Mammo-CLIP B5 | RSNA-trained classifier with TRUST-style loss components |
| DINOv2 RSNA | General-purpose DINOv2 | Frozen backbone; new RSNA cancer head |
| ResNet-50 RSNA | ImageNet | RSNA fine-tuning |
| GMIC RSNA fine-tuned | Official NYU GMIC checkpoint | Partial specialist fine-tuning on RSNA |
| NYU Four-View RSNA fine-tuned | Official NYU checkpoint | Classification-head-only RSNA fine-tuning |

CE/TRUST configuration recorded in the repository: 20 epochs, batch size 80, 625 steps/epoch, learning rate 3e-5, weight decay 1e-4, seed 42. TRUST-style training uses focal loss (gamma 2) and dynamic dismissal loss (margin 0.10, lambda 0.05).

TRUST is an independent implementation/reproduction using project code and RSNA data, not the original authors' checkpoint or an exact end-to-end reproduction claim.

GMIC fine-tuning:
- Partial specialist fine-tuning.
- BF16, batch size 64.
- Best checkpoint epoch 1.
- RSNA val_calib AUROC 0.8570.
- Checkpoint SHA-256 is recorded in `agent1_handoff.json`.

NYU fine-tuning:
- Head-only, 533,520 trainable parameters.
- Best checkpoint epoch 5.
- RSNA val_calib AUROC 0.8013.
- Checkpoint SHA-256 is recorded in `agent1_handoff.json`.

This improves source-label comparability but does not make architecture, pretraining, optimization, losses or trainable parameters identical.

## 7.3 Original pretrained Experiment 2 models

- GMIC pretrained.
- NYU Four-View pretrained.
- GLAM pretrained.
- End2End CBIS-DDSM pretrained.

No RSNA fine-tuning; no target threshold selection; no arbitrary 0.5 cutoff. Only AUROC/AUPRC are reported.

---

# 8. Threshold protocol and prediction integrity

## 8.1 Source thresholds

Model-specific RSNA val_calib thresholds target empirical sensitivity:
- Primary: 98%.
- Secondary: 95%.

Thresholds are frozen before external outcome evaluation.

Six RSNA-supervised thresholds:

| Model | RSNA 98% | RSNA 95% |
|---|---:|---:|
| CE-only | 0.096193 | 0.124415 |
| TRUST-style | 0.179548 | 0.195463 |
| DINOv2 RSNA | 0.183436 | 0.206516 |
| ResNet-50 RSNA | 0.000993 | 0.006931 |
| GMIC RSNA fine-tuned | 0.130208 | 0.158398 |
| NYU Four-View RSNA fine-tuned | 0.047732 | 0.069086 |

The original pretrained GMIC/NYU primary configurations have different thresholds, recorded in their own calibration artifacts. Do not confuse them with the later fine-tuned variants.

## 8.2 Aggregation and input rules

- Single-image scores are aggregated to examination level using the documented maximum rule.
- NYU Four-View uses the required four-view examination input and its documented 10-TTA configuration.
- No missing views are fabricated.
- Primary matched comparisons use the same examinations where all included models can validly run.

## 8.3 Label quarantine and locking

For source-frozen experiments:
1. Define eligibility using label-blind metadata.
2. Generate predictions.
3. Verify coverage and reject missing/duplicate IDs.
4. Hash and lock predictions.
5. Only then join protected target outcomes.
6. Calculate evaluation metrics.

Target cancer labels are not used for model training, checkpoint selection, threshold selection, preprocessing tuning or calibration.

Experiment 2 is different: no compatible original threshold was available, so thresholded metrics are not reported.

## 8.4 Provenance

The IMDB execution report records all six checkpoint hashes, prediction hashes and frozen thresholds. All six models produced 1,665 examination predictions with zero crop fallbacks. Predictions were SHA-256 locked before outcome join.

---

# 9. Results

## 9.1 Original six-model NLBS benchmark at frozen RSNA 98%

Primary matched cohort: 6,184 examinations, 151 cancer-positive and 6,033 non-cancer.

| Model | AUROC (95% CI) | AUPRC | TP | FN | TN | FP | Sensitivity | Specificity | FPR | Dismissal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE-only | 0.7089 (0.6668–0.7463) | 0.0548 | 136 | 15 | 1,870 | 4,163 | 90.07% | 31.00% | 69.00% | 30.48% |
| TRUST-style | 0.7040 (0.6617–0.7423) | 0.0539 | 128 | 23 | 2,424 | 3,609 | 84.77% | 40.18% | 59.82% | 39.57% |
| DINOv2 RSNA | 0.6299 (0.5861–0.6710) | 0.0425 | 148 | 3 | 595 | 5,438 | 98.01% | 9.86% | 90.14% | 9.67% |
| ResNet-50 RSNA | 0.6452 (0.5935–0.6941) | 0.1039 | 147 | 4 | 327 | 5,706 | 97.35% | 5.42% | 94.58% | 5.35% |
| GMIC pretrained | 0.8541 (0.8187–0.8874) | 0.3437 | 147 | 4 | 1,497 | 4,536 | 97.35% | 24.81% | 75.19% | 24.27% |
| NYU Four-View pretrained | 0.7925 (0.7551–0.8280) | 0.1490 | 151 | 0 | 120 | 5,913 | 100.00% | 1.99% | 98.01% | 1.94% |

Interpretation:
- NYU caught all 151 observed cancers but dismissed only 1.94% of examinations.
- DINOv2 reached 98.01% sensitivity but dismissed only 9.67%.
- ResNet reached 97.35% sensitivity and dismissed only 5.35%.
- GMIC had the highest AUROC and 24.27% dismissal, but observed sensitivity was 97.35%, below the 98% target.
- CE and TRUST dismissed more examinations but missed 15 and 23 cancers.

This is a sensitivity–specificity/review-burden trade-off. Retaining a non-cancer exam means human review, not an AI cancer diagnosis.

## 9.2 NLBS secondary 95% source threshold

| Model | TP | FN | TN | FP | Sensitivity | Specificity | FPR | Dismissal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CE-only | 121 | 30 | 3,041 | 2,992 | 80.13% | 50.41% | 49.59% | 49.66% |
| TRUST-style | 122 | 29 | 3,019 | 3,014 | 80.79% | 50.04% | 49.96% | 49.29% |
| DINOv2 RSNA | 142 | 9 | 1,069 | 4,964 | 94.04% | 17.72% | 82.28% | 17.43% |
| ResNet-50 RSNA | 128 | 23 | 1,200 | 4,833 | 84.77% | 19.89% | 80.11% | 19.78% |
| GMIC pretrained | 141 | 10 | 2,369 | 3,664 | 93.38% | 39.27% | 60.73% | 38.47% |
| NYU Four-View pretrained | 150 | 1 | 964 | 5,069 | 99.34% | 15.98% | 84.02% | 15.60% |

The intended source sensitivity does not automatically transfer to the target.

## 9.3 Source-to-NLBS comparison

Source AUROC is from patient-disjoint cross-fitting within RSNA val_calib. External results use thresholds selected on full RSNA val_calib.

| Model | RSNA OOF AUROC | NLBS AUROC | RSNA OOF sensitivity at 98% | NLBS sensitivity |
|---|---:|---:|---:|---:|
| CE-only | 0.7428 | 0.7089 | 98.97% | 90.07% |
| TRUST-style | 0.7442 | 0.7040 | 98.97% | 84.77% |
| DINOv2 RSNA | 0.6302 | 0.6299 | 96.91% | 98.01% |
| ResNet-50 RSNA | 0.6580 | 0.6452 | 97.94% | 97.35% |
| GMIC pretrained | 0.8301 | 0.8541 | 98.97% | 97.35% |
| NYU pretrained | 0.7721 | 0.7925 | 96.91% | 100.00% |

External behaviour is heterogeneous: CE/TRUST lose sensitivity; DINOv2/NYU preserve or exceed the source target in this sample; ResNet/GMIC are close but below 98%.

## 9.4 Experiment 1 — Common RSNA supervision

| Model | RSNA val_calib AUROC | NLBS AUROC | NLBS sensitivity @98 | Missed | Dismissal |
|---|---:|---:|---:|---:|---:|
| CE-only | 0.7428 | 0.7089 | 90.07% | 15 | 30.48% |
| TRUST-style | 0.7442 | 0.7040 | 84.77% | 23 | 39.57% |
| DINOv2 RSNA | 0.6302 | 0.6299 | 98.01% | 3 | 9.67% |
| ResNet-50 RSNA | 0.6580 | 0.6452 | 97.35% | 4 | 5.35% |
| GMIC RSNA fine-tuned | 0.8570 | 0.8624 | 96.03% | 6 | 33.15% |
| NYU RSNA fine-tuned | 0.8013 | 0.7846 | 96.69% | 5 | 14.68% |

GMIC fine-tuned had the highest AUROC among common-RSNA-supervised configurations but did not preserve 98% target sensitivity.

## 9.5 Experiment 2 — Original pretrained models on NLBS

No RSNA fine-tuning, no target threshold, no arbitrary 0.5 cutoff.

| Original model | AUROC (95% CI) | AUPRC |
|---|---:|---:|
| GMIC pretrained | 0.8541 (0.8187–0.8874) | 0.3437 |
| GLAM pretrained | 0.8006 (0.7613–0.8371) | 0.1163 |
| NYU Four-View pretrained | 0.7925 (0.7551–0.8280) | 0.1490 |
| End2End CBIS-DDSM | 0.5292 (0.4796–0.5783) | 0.0446 |

Thresholded metrics are not available/claimed for this experiment.

## 9.6 China — CMMD

Common four-view cohort: N=826, 765 positive and 61 negative.

| Model | AUROC | Sensitivity @ frozen RSNA 98 | Missed cancers |
|---|---:|---:|---:|
| CE-only | 0.6414 | 48.76% | 392 |
| TRUST-style | 0.6474 | 45.36% | 418 |
| DINOv2 RSNA | 0.6567 | 70.98% | 222 |
| ResNet-50 RSNA | 0.4741 | 99.35% | 5 |
| GMIC RSNA fine-tuned | 0.7059 | 96.86% | 24 |
| NYU RSNA fine-tuned | 0.7137 | 92.94% | 54 |

Only 61 negative examinations are available in this matched diagnostic cohort. ResNet retained all 61 non-cancer cases at the primary threshold while detecting nearly all cancers. This is not population-screening workload evidence.

Full CMMD cohort N=1,775, 1,310 positive. View-agnostic AUROCs: GMIC 0.7671, DINOv2 0.6794, TRUST 0.6654, CE 0.6631, ResNet 0.5776.

## 9.7 Turkey — LUMINA

N=468, 218 positive and 250 non-cancer; five models, NYU Four-View excluded.

| Model | AUROC | Sensitivity @ frozen RSNA 98 | Missed cancers |
|---|---:|---:|---:|
| CE-only | 0.6693 | 95.87% | 9 |
| TRUST-style | 0.6708 | 94.04% | 13 |
| DINOv2 RSNA | 0.5730 | 92.20% | 17 |
| ResNet-50 RSNA | 0.5753 | 89.91% | 22 |
| GMIC RSNA fine-tuned | 0.7426 | 93.58% | 14 |

Diagnostic/pathology-enriched cohort; not population screening.

## 9.8 India — IMDB strict pathology-confirmed analysis

Primary release-wise analyses:
- r1 N=61: 60 malignant, 1 benign. Specificity/AUROC uninformative.
- r2 N=223: 192 malignant, 31 benign.
- Combined N=284: 252 malignant, 32 benign. Secondary because cross-release independence is unverified.

r2 strict results:

| Model | AUROC | AUPRC | Sensitivity @98 | Missed | Specificity |
|---|---:|---:|---:|---:|---:|
| CE-only | 0.5061 | 0.8649 | 91.15% | 17 | 9.68% |
| TRUST-style | 0.5040 | 0.8634 | 88.54% | 22 | 9.68% |
| DINOv2 RSNA | 0.5204 | 0.8822 | 98.96% | 2 | 0.00% |
| ResNet-50 RSNA | 0.5632 | 0.8817 | 98.44% | 3 | 0.00% |
| GMIC RSNA fine-tuned | 0.5109 | 0.8824 | 96.35% | 7 | 0.00% |
| NYU RSNA fine-tuned | 0.5576 | 0.8909 | 99.48% | 1 | 0.00% |

AUPRC is high partly because the cohort is 86.1% cancer-positive. AUROC is near 0.5. Only 31 benign cases are available in r2.

## 9.9 India — IMDB original-label exploratory analysis

Combined clean cohort N=1,663, 252 positive and 1,411 original-label negative. Of the negatives, 1,379 lack adequate follow-up.

| Model | AUROC | AUPRC | Sensitivity @98 | Missed | Apparent specificity |
|---|---:|---:|---:|---:|---:|
| CE-only | 0.5444 | 0.1779 | 93.25% | 17 | 11.91% |
| TRUST-style | 0.5421 | 0.1773 | 91.27% | 22 | 14.67% |
| DINOv2 RSNA | 0.5102 | 0.1660 | 99.21% | 2 | 0.35% |
| ResNet-50 RSNA | 0.5182 | 0.1760 | 98.41% | 4 | 1.28% |
| GMIC RSNA fine-tuned | 0.5180 | 0.1694 | 96.83% | 8 | 4.25% |
| NYU Four-View RSNA fine-tuned | 0.5154 | 0.1661 | 99.60% | 1 | 0.85% |

These are apparent specificity values, not validated specificity, NPV or screening dismissal. The negative reference standard is weak.

## 9.10 UK — MIAS legacy digitized film

N=161 bilateral MLO pairs, 52 malignant, 109 non-malignant. NYU Four-View excluded.

| Model | AUROC (95% CI) | AUPRC | Sensitivity @98 | Missed |
|---|---:|---:|---:|---:|
| CE-only | 0.5258 (0.4360–0.6191) | 0.3426 | 94.23% | 3 |
| TRUST-style | 0.5319 (0.4435–0.6247) | 0.3419 | 86.54% | 7 |
| DINOv2 RSNA | 0.5567 (0.4505–0.6529) | 0.3981 | 7.69% | 48 |
| ResNet-50 RSNA | 0.4486 (0.3530–0.5492) | 0.3064 | 65.38% | 18 |
| GMIC RSNA fine-tuned | 0.5453 (0.4502–0.6397) | 0.3965 | 15.38% | 44 |

All five models had near-chance ranking on this small legacy-film cohort. The below-threshold fraction is not clinical screening dismissal.

---

# 10. Ablations and cross-model analyses

## 10.1 GMIC original versus RSNA fine-tuned

| Metric | GMIC original | GMIC RSNA fine-tuned |
|---|---:|---:|
| NLBS AUROC | 0.8541 | 0.8624 |
| NLBS AUPRC | 0.3437 | 0.3345 |
| Sensitivity @98 | 97.35% | 96.03% |
| Missed cancers | 4 | 6 |
| Dismissal | 24.27% | 33.15% |
| Specificity | 24.81% | 33.88% |

Fine-tuning slightly increased AUROC and dismissal, but missed two more cancers.

## 10.2 NYU original versus RSNA fine-tuned

| Metric | NYU original | NYU RSNA fine-tuned |
|---|---:|---:|
| NLBS AUROC | 0.7925 | 0.7846 |
| NLBS AUPRC | 0.1490 | 0.1599 |
| Sensitivity @98 | 100.00% | 96.69% |
| Missed cancers | 0 | 5 |
| Dismissal | 1.94% | 14.68% |
| Specificity | 1.99% | 14.97% |

Fine-tuning increased dismissal/specificity but missed five cancers versus zero in the original model.

These are within-architecture training-regime comparisons, not controlled causal ablations. The experiments were added after earlier NLBS results were observed and used one selected checkpoint each.

## 10.3 Cross-model missed-cancer overlap

At the primary 98% threshold in the original six-model NLBS benchmark:
- 121/151 cancers were missed by none of the six models.
- 30/151 were missed by at least one.
- NYU original missed zero.
- CE and TRUST jointly missed 12.
- TRUST alone missed seven.
- DINOv2 alone missed three.
- ResNet alone missed three.
- Other overlap patterns involved small numbers.

At 95%, 93/151 were missed by none and 58 were missed by at least one.

This suggests model errors are not identical. It does not prove that an ensemble would improve safety; any ensemble would need a separately specified protocol and independent validation.

## 10.4 Full-cohort and cluster-collapsed analyses

The original six-model report includes:
- Matched four-view examination-level primary cohort.
- Full view-agnostic secondary cohort.
- Cluster-collapsed secondary analysis.

Broad patterns persist, but denominators and eligibility differ. Do not merge them into one unlabelled comparison.

## 10.5 Analyses not completed

The study has not completed:
- Three- or five-seed repeats for all RSNA-trained models.
- Full component ablation of TRUST losses.
- Systematic loss-function ablation for every architecture.
- Controlled preprocessing ablations across resolution, bit depth, orientation and vendor.
- Controlled architecture-only comparison.
- Formal leave-one-RSNA-site-out training/testing.
- Prospective workflow validation.

Do not call the current study a complete architecture ablation study.

---

# 11. Statistical analysis and uncertainty

Repository methods include:
- Patient-disjoint two-fold cross-fitting within RSNA val_calib.
- Model-specific empirical source thresholds.
- 2,000-replicate cluster bootstrap confidence intervals.
- Paired model comparisons and McNemar tests in the primary NLBS benchmark.
- Cluster-collapsed sensitivity analyses.
- Checkpoint and prediction SHA-256 locks.

The reported external confidence intervals are conditional on the frozen thresholds. They do not necessarily propagate uncertainty in estimating the source threshold from a finite calibration cohort.

Before submission:
1. Verify bootstrap units and cluster definitions per dataset.
2. Report patients/clusters as well as exams/images.
3. Add or justify multiple-comparison correction.
4. Discuss source-threshold estimation uncertainty.
5. State AUPRC prevalence baselines.
6. Avoid strong specificity conclusions from 31/32 IMDB benign cases, 61 CMMD negatives or 161 MIAS pairs.
7. Verify all confusion-matrix denominators from the locked predictions.

---

# 12. Achievements and what was not achieved

## Computational achievements

- Original six-model NLBS benchmark completed.
- Three expanded experiments completed.
- GMIC and NYU RSNA fine-tuning completed.
- Original pretrained model comparison completed.
- Six RSNA-supervised models evaluated on NLBS, CMMD and LUMINA where compatible.
- Six models evaluated on IMDB common four-view FFDM.
- Five eligible view-agnostic models evaluated on MIAS.
- Prediction locks generated and verified.
- IMDB: 12,674/12,674 DICOMs verified.
- MIAS: 322/322 PGMs verified.
- 23/23 focused CPU tests passed after IMDB/MIAS integration.
- Earlier Phase 2 full test suite: 94 passed, 2 skipped; specialist suite 14/14 passed.

## Scientific achievements

The study provides evidence that:
- High sensitivity alone does not establish useful screening triage.
- High sensitivity can coexist with very low specificity and low dismissal.
- Some models lose sensitivity at frozen source thresholds.
- Ranking and threshold-transfer failures can differ.
- Fine-tuning changes GMIC and NYU trade-offs differently.
- Model behaviour changes across screening, diagnostic, oncology and legacy-film settings.
- Missed-cancer sets are not identical across models.

## Not achieved

- No proof that all mammography AI models fail on all unseen hospitals.
- No second independent population-screening target cohort.
- No prospective clinical safety/workflow evidence.
- No new algorithm.
- No Paper 2 UPA/AnchorShift completion.
- No full multi-seed robustness study.
- No guarantee that all IMDB negative labels are correct.
- No evidence that MIAS represents modern UK screening.

---

# 13. Novelty and closest competing literature

This is a major risk area. The manuscript must compare itself directly with the closest studies.

| Competing work | Existing contribution | Consequence for our claim |
|---|---|---|
| Chłędowski et al., Meta-Repository (2025) [14] | Five open-source models across seven datasets, standardized evaluation, AUROC/AUPRC and bootstrap; includes GMIC, GLAM and End2End families | Exp2 model comparison and generic multi-dataset benchmarking are not novel by themselves |
| Gabbualoy et al., Cross-Sensor/Cross-Population Generalization (Sensors 2026) [15] | ResNet-50, DINOv2, Rad-DINO, Mammo-CLIP B5 and Mammo-FM; CBIS-DDSM source; CMMD, DMID and MIAS targets; three seeds, ablations and formal statistics | Very close competitor; overlaps model families and CMMD/MIAS datasets |
| TRUST (2026 preprint) [16] | High-sensitivity mammography dismissal, RSNA/NLBS evaluation and target-label threshold selection | High-sensitivity dismissal and RSNA-to-NLBS transfer are already studied; strict source-only transfer is a protocol distinction |
| UPA (2023) [17] | Unsupervised prediction alignment under acquisition shift, including mammography | Label-free target adaptation is not novel by itself |
| Bernstein et al. (2026) [18] | Statistical framework for risks/benefits of AI automation in screening mammography | Workload/FOR metrics are not new by themselves |
| Rothwell et al. (2026) [19] | Eight commercial algorithms on 22,778 UK screening mammograms from two sites; local thresholding; useful triage observed | Disproves broad claims that mammography AI cannot provide useful triage; differs from our public models and RSNA-frozen threshold transfer |
| Garrucho et al. (2022) [20] | Large multi-centre mammography domain generalization study | Multi-centre domain generalization is not new |
| Chen et al. (MICCAI 2025) [21] | Domain generalization for mammogram classification | Domain-specific feature suppression is already explored |
| Yang et al., MammoDG (2026) [22] | Generalizable multi-centre breast cancer screening domain generalization | Mammography domain generalization is an active field |

## Candidate contribution

The strongest candidate distinction is the **specific source-frozen operating protocol and analysis**:

1. Model-specific high-sensitivity thresholds selected on RSNA source labels.
2. Thresholds frozen before external outcome evaluation.
3. No target cancer labels used for threshold selection or adaptation in primary experiments.
4. Examination-level evaluation focused on cancer sensitivity and non-cancer review burden.
5. Separate analysis of discrimination changes, score shifts and threshold transfer.
6. Cross-model missed-cancer overlap.
7. Original versus RSNA-fine-tuned GMIC/NYU comparison.
8. Clinical roles of screening, diagnostic, oncology and legacy-film cohorts kept separate.

This is a candidate contribution, not a confirmed novelty claim. It must be shown to differ materially from TRUST 2026 and the Sensors 2026 benchmark.

## Claims not defensible

Do not claim:
- No existing mammography AI model works on unseen data.
- All mammography AI models are inherently bad cancer classifiers.
- All models fail at every unseen hospital.
- Cross-dataset benchmarking is new.
- High-sensitivity dismissal is new.
- Unlabeled adaptation is new.
- The study proves universal clinical unsafety.
- The study is first to evaluate multiple countries or model families.

## Recommended defensible claim

The evaluated public research-model configurations showed substantial and cohort-dependent limitations in preserving source-calibrated high-sensitivity triage behaviour. High cancer sensitivity frequently coexisted with poor non-cancer specificity and limited dismissal, while other configurations lost sensitivity under the frozen source threshold. These findings show that AUROC and cancer sensitivity alone are insufficient to establish useful external screening-triage performance. Conclusions are limited to the evaluated models, cohorts, preprocessing and reference standards.

---

# 14. Recommended contribution statement

Subject to the final novelty audit, the paper can make three contributions:

1. **Source-frozen examination-level evaluation:** matched multi-model benchmark transferring RSNA-calibrated 98%/95% thresholds unchanged to an external screening cohort, without target cancer labels.
2. **Clinically interpretable failure analysis:** joint reporting of cancer misses, non-cancer review burden, specificity, dismissal, score shifts and cross-model missed-cancer overlap rather than AUROC alone.
3. **Training/domain comparison:** original pretrained versus RSNA-supervised specialist variants and external evaluation across screening, diagnostic/oncology and legacy-film cohorts, with explicit clinical-role limitations.

No new architecture or algorithm is introduced.

---

# 15. Proposed manuscript conclusion

Across the evaluated mammography AI configurations, source-calibrated high-sensitivity thresholds did not consistently preserve the intended combination of cancer sensitivity and non-cancer examination dismissal when transferred to external cohorts. On the Canadian screening cohort, some models retained nearly all observed cancers but flagged a large proportion of non-cancer examinations for human review, whereas models achieving greater dismissal missed more cancers. Additional diagnostic and legacy-film evaluations revealed cohort- and modality-dependent changes in ranking performance and fixed-threshold behaviour. These findings show that high AUROC or high cancer sensitivity alone is insufficient to establish useful external screening-triage performance. The findings are specific to the evaluated models and cohorts and do not establish universal failure or clinical unsafety of mammography AI.

---

# 16. Stage 7 — Remaining work before submission

The computational experiments are complete. Remaining tasks are scientific synthesis and publication preparation.

1. Reconcile all denominators and checkpoint/threshold provenance.
2. Re-run final tables directly from locked prediction artifacts.
3. Complete paired statistical analysis, multiplicity handling and threshold-uncertainty discussion.
4. Obtain breast-imaging clinician input on useful sensitivity/specificity/dismissal operating points.
5. Perform an adversarial novelty review directly against TRUST 2026, Sensors 2026, Meta-Repository and the 25 November 2026 UK commercial-system evaluation.
6. Complete CLAIM 2024 [23] and STARD-AI 2025 [24].
7. Write Methods, Results, Discussion and limitations.
8. Obtain independent statistical and clinical review.
9. Select journals only after the novelty assessment.

A second independent screening cohort would materially strengthen the paper, but it is not present in the completed experiments. IMDB and MIAS do not substitute for it.

No additional model training or GPU inference is recommended unless the final audit identifies a specific scientific gap.

---

# 17. Reproducibility and artifact index

**Main benchmark**
- `reports/paper1/six_model_final/six_model_summary.md`
- `reports/paper1/six_model_final/six_model_summary.json`

**Experiment 1**
- `reports/paper1/expanded/exp1/`
- `reports/paper1/expanded/exp1/agent1_handoff.json`

**Experiment 2**
- `reports/paper1/expanded/exp2/exp2_summary.md`
- `reports/paper1/expanded/exp2/exp2_summary.json`

**Experiment 3**
- `reports/paper1/expanded/exp3/eval/exp3_summary.md`
- `reports/paper1/expanded/exp3/eval/exp3_summary.json`

**IMDB / MIAS**
- `reports/paper1/expanded/exp3/imdb_mias/imdb_download_audit.md`
- `reports/paper1/expanded/exp3/imdb_mias/imdb_label_audit.md`
- `reports/paper1/expanded/exp3/imdb_mias/imdb_model_eligibility.md`
- `reports/paper1/expanded/exp3/imdb_mias/imdb_scientific_resolution_plan.md`
- `reports/paper1/expanded/exp3/imdb_mias/imdb_results.md`
- `reports/paper1/expanded/exp3/imdb_mias/imdb_results.json`
- `reports/paper1/expanded/exp3/imdb_mias/imdb_execution_summary.md`
- `reports/paper1/expanded/exp3/imdb_mias/mias_label_audit.md`
- `reports/paper1/expanded/exp3/imdb_mias/mias_model_eligibility.md`
- `reports/paper1/expanded/exp3/imdb_mias/mias_results.md`
- `reports/paper1/expanded/exp3/imdb_mias/final_external_expansion_summary.md`

**Execution logs**
- `research_logs/2026-11-25_paper1_expanded_phase2_execution_complete.md`
- `research_logs/2026-11-26_paper1_exp3_imdb_mias_expansion.md`

Raw medical images and protected patient data are stored outside GitHub. Do not commit raw DICOMs, PGM images, credentials, secrets or restricted model weights.

---

# 18. Compute and budget record

The earlier three-experiment Phase 2 report recorded approximately $22.51 in combined project usage against the original $30 planning cap.

The later IMDB/MIAS execution report records:
- Pre-expansion Ephemeral Apps baseline: $9.94.
- Final Ephemeral Apps usage: $23.46.
- Incremental expansion usage: $13.52.
- Expansion planning target: $5.50.
- Expansion target overrun: $8.02.
- Reported payment-method charge: $0.00, covered by Starter credits and allowances.
- Remaining Starter credits reported: $6.54.
- Running Modal applications: zero.

The $13.52 incremental usage is recorded compute usage, not merely an estimate. A $0 payment-method charge does not mean compute was free; credits were consumed.

Reconcile the project-wide total against the actual billing ledger before formal financial statements. Do not repeat the older $22.51 figure as the final project cost without accounting for the subsequent expansion.

---

# 19. Paper 1 / Paper 2 separation

Paper 1 is an evaluation/benchmarking study and introduces no new algorithm.

Paper 2 (AnchorShift) asks whether unlabeled-target adaptation or a new transfer method can improve high-sensitivity triage beyond UPA. Its UPA reproduction and target-label reference experiments remain separate and incomplete.

Do not duplicate Paper 1 baseline tables as the novelty of Paper 2. Do not mix Paper 2 adaptation claims into Paper 1. If the final contributions are not independently sufficient, consider one stronger unified paper with transparent disclosure rather than salami-slicing.

---

# 20. References

Verify exact author metadata, version, page range and citation details against the publisher record before submission.

## Datasets

[1] Trivedi et al. Open-Source Dataset for the RSNA Screening Mammography Cancer Detection Challenge. *Radiology: Artificial Intelligence* (2026). https://doi.org/10.1148/ryai.250375

[2] Kendall et al. Full Field Digital Mammography Dataset from a Population Screening Program. *Scientific Data* 12, 1479 (2025). https://doi.org/10.1038/s41597-025-05866-0

[3] Cui et al. The Chinese Mammography Database (CMMD): An Online Mammography Database with Biopsy Confirmed Types. *Scientific Data* (2023). https://doi.org/10.1038/s41597-023-02025-1

[4] LUMINA dataset/benchmark paper, CVPR 2026 / arXiv:2603.14644. https://arxiv.org/abs/2603.14644

[5] The Indian Mammography DataBase (IMDB): A Versioned Open Mammography Resource from a Screening-Naive Indian Population for AI Research. *MELBA* (2026). https://doi.org/10.59275/j.melba.2026-bd61

[6] Mammographic Image Analysis Society (MIAS) database v1.21. University of Cambridge Apollo. https://doi.org/10.17863/CAM.105113

## Model and architecture references

[7] Ghosh et al. Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography. MICCAI 2024. https://doi.org/10.1007/978-3-031-72390-2_59

[8] Shen et al. Globally-Aware Multiple Instance Classifier for Breast Cancer Screening. MLMI 2019. https://doi.org/10.1007/978-3-030-32692-0_3

[9] McKinney et al. International evaluation of an AI system for breast cancer screening. *Nature* 577, 89–94 (2020). https://doi.org/10.1038/s41586-019-1799-6

[10] Wu et al. Deep neural networks improve radiologists’ performance in breast cancer screening. *IEEE Transactions on Medical Imaging* (2019). https://doi.org/10.1109/TMI.2019.2945514

[11] Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193 (2023). https://arxiv.org/abs/2304.07193

[12] He et al. Deep Residual Learning for Image Recognition. CVPR 2016. https://doi.org/10.1109/CVPR.2016.90

[13] Shen et al. Deep Learning to Improve Breast Cancer Detection on Screening Mammography. *Scientific Reports* (2019). https://doi.org/10.1038/s41598-019-48995-4

## Closest competing work and related methods

[14] Chłędowski et al. Meta-Repository of Screening Mammography Classifiers. *Studies in Health Technology and Informatics* 329, 1884–1885 (2025). https://doi.org/10.3233/SHTI251263

[15] Gabbualoy et al. Cross-Sensor and Cross-Population Generalization of Deep Learning Models for Digital Mammography: A Controlled Four-Country Benchmark of Five Backbone Architectures with Statistical Significance Testing. *Sensors* 26(12), 3911 (2026). https://doi.org/10.3390/s26123911

[16] Shafie / current arXiv metadata: TRUST: Threshold-Recalibrated Uncertainty-Safe Training for Certified Dismissal in Breast Cancer Screening. arXiv:2609.00300 (2026). https://arxiv.org/abs/2609.00300

[17] Roschewitz et al. Automatic correction of performance drift under acquisition shift in medical image classification. *Nature Communications* 14, 6608 (2023). https://doi.org/10.1038/s41467-023-42396-y

[18] Bernstein et al. A novel statistical framework for quantifying risks and benefits of AI automation in screening mammography. *PLOS Digital Health* (2026). https://doi.org/10.1371/journal.pdig.0001231

[19] Rothwell et al. Independent evaluation of eight deep learning breast cancer detection algorithms as a second reader and for triage in a UK breast screening cohort. *European Radiology* (25 November 2026). https://doi.org/10.1007/s00330-026-12997-4

[20] Garrucho et al. Domain generalization in deep learning based mass detection in mammography: A large-scale multi-center study. *Artificial Intelligence in Medicine* 132, 102386 (2022). https://doi.org/10.1016/j.artmed.2022.102386

[21] Chen et al. Domain Generalization for Mammogram Classification by Suppressing Domain-Specific Features. MICCAI 2025. https://doi.org/10.1007/978-3-032-04981-0_17

[22] Yang et al. MammoDG: Generalisable Deep Learning Advances Cross-Domain Multi-Center Breast Cancer Screening. *International Journal of Computer Vision* (2026). https://doi.org/10.1007/s11263-026-02979-w

## Reporting standards

[23] Tejani et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiology: Artificial Intelligence* 6(4), e240300 (2024). https://doi.org/10.1148/ryai.240300

[24] Sounderajah et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nature Medicine* 31, 3283–3289 (2025). https://doi.org/10.1038/s41591-025-03953-8

## Prospective screening workflow evidence

[25] Lång et al. AI-supported mammography screening with standard double reading in the MASAI trial. *Lancet Oncology* (2023). https://doi.org/10.1016/S1470-2045(23)00298-X

[26] Dembrower et al. ScreenTrustCAD: AI-supported mammography screening workflow evaluation. *The Lancet Digital Health* (2023). https://doi.org/10.1016/S2589-7500(23)00153-X

---

# 21. Final status and manuscript handoff

**Computational status:** Planned Paper 1 experiments and IMDB/MIAS expansion completed.

**Scientific status:** Substantial retrospective evidence assembled; final statistical audit and adversarial novelty review remain.

**Novelty:** Not confirmed. The strongest candidate distinction is source-frozen high-sensitivity examination-level triage without target cancer labels, combined with analysis of score/threshold transfer and missed-cancer overlap. This must be directly compared with TRUST 2026 and the Sensors 2026 benchmark.

**Clinical validation:** Limited. NLBS is the only independent population-screening target cohort. Other external datasets are diagnostic/tertiary-care or legacy-film stress tests.

**Q1 status:** Q1 is a goal, not a demonstrated outcome. Do not call the paper Q1-ready until the closest-literature comparison, clinical interpretation, statistical audit and reporting checklists are complete.

**Recommended next action:** Freeze new compute and dataset expansion. Complete Stage 7: final statistical synthesis, adversarial novelty audit, independent clinical/statistical review, manuscript writing and journal selection.

This dossier is the consolidated research handoff for Paper 1. Every manuscript table, figure and claim must be traceable to the underlying report, machine-readable result, locked prediction artifact or cited publication.
