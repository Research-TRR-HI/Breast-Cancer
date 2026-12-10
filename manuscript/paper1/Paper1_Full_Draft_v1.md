# Paper 1 — Full Manuscript Draft (v1)

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Governing Research Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Anonymized Abbreviated Title Page

**Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort

**Short Running Title:** External Evaluation of Source-Calibrated Mammography AI

**Article Type:** Original Research

**Summary Statement:** Source-calibrated mammography artificial intelligence models failed to preserve both high cancer sensitivity and meaningful noncancer dismissal on an external Canadian screening cohort, showing divergent failure patterns across secondary cohorts. *(245 characters, no abbreviations)*

**Key Points:**
- Across 6,184 matched four-view Canadian screening examinations (151 cancers), no source-calibrated model simultaneously preserved the intended 98% cancer sensitivity target and dismissed more than 10% of examinations.
- High discrimination did not guarantee threshold stability: the top-ranking pretrained model achieved an area under the receiver operating characteristic curve (AUROC) of 0.8541 yet missed four cancers (97.35% sensitivity) at its frozen source threshold, while fine-tuning on source data increased dismissal but added missed cancers.
- Secondary external cohorts revealed distinct failure mechanisms—downward score shifts in biopsy-enriched diagnostic cohorts, near-chance discrimination with upward score shifts in post-treatment oncology mammograms, and score collapse on legacy digitized film.

**Keywords:** Breast cancer screening, Mammography, Artificial intelligence, External validation, Triage

**Abbreviations:**
- AI = artificial intelligence
- AUPRC = area under the precision-recall curve
- AUROC = area under the receiver operating characteristic curve
- BCE = binary cross-entropy
- CI = confidence interval
- FFDM = full-field digital mammography
- GMIC = Globally-Aware Multiple Instance Classifier
- NLBS = Northern Lights Breast Screening
- NYU = New York University
- RSNA = Radiological Society of North America

---

## Abstract

**Purpose:** To evaluate whether source-calibrated mammography artificial intelligence (AI) models preserve high cancer sensitivity while dismissing noncancer examinations in unseen screening and secondary cohorts.

**Materials and Methods:** Six primary configurations—four trained or fine-tuned on Radiological Society of North America (RSNA) data (2,382 validation patients; 97 cancers) and two pretrained models—plus four expanded configurations were evaluated retrospectively. Thresholds targeting 98% empirical sensitivity were selected on RSNA and frozen before outcome joining. Primary evaluation used the Canadian Northern Lights Breast Screening (NLBS) four-view cohort (6,184 examinations; 5,868 clusters; 151 cancers). Secondary stress tests comprised diagnostic (CMMD, 826; LUMINA, 468), tertiary-oncology (IMDB, 1,663), and digitized-film (MIAS, 161) cohorts without pooling. Metrics used 2,000-replicate cluster bootstrap confidence intervals (CIs).

**Results:** On NLBS at frozen 98% thresholds, DINOv2 RSNA achieved 98.01% sensitivity (148/151; 9.67% dismissal; AUROC, 0.6299) and pretrained NYU Four-View achieved 100.00% sensitivity (151/151; 1.94% dismissal; AUROC, 0.7925). Pretrained GMIC achieved the highest AUROC (0.8541 [95% CI: 0.8187, 0.8874]) with 97.35% sensitivity (147/151; 24.27% dismissal). Cross-entropy and TRUST-style EfficientNet-B5 models dismissed 30.48% and 39.57% of examinations but dropped to 90.07% and 84.77% sensitivity. RSNA fine-tuning of GMIC and NYU increased dismissal (33.15% and 14.68%) but reduced sensitivity (96.03% and 96.69%). Secondary cohorts showed downward score shifts (CMMD sensitivity, 45.36%–48.76% for EfficientNet-B5), near-chance IMDB discrimination (AUROC, 0.5035–0.5515), and MIAS score collapse (7.69%–15.38% sensitivity for DINOv2 and fine-tuned GMIC).

**Conclusion:** High discrimination alone does not ensure that source-frozen mammography AI thresholds preserve high sensitivity and useful noncancer dismissal in unseen screening settings.

---

## Introduction

Population mammography screening reduces breast cancer mortality, yet radiologists must interpret large volumes of normal examinations to detect a small number of cancers (1). Artificial intelligence (AI) systems have therefore been proposed to triage low-suspicion examinations and potentially dismiss noncancer studies from manual reading (2). Recent randomized and retrospective studies show that AI-supported screening can reduce workload without sacrificing cancer detection when integrated into controlled clinical workflows (3–5).

However, reliable triage requires two distinct capabilities. First, a model must rank cancer-positive examinations above noncancer examinations. Second, when a fixed decision threshold is applied at an unseen hospital, the model must still retain nearly every cancer while dismissing a meaningful share of noncancer examinations. A model that detects every cancer by retaining almost all studies offers little workload relief, whereas a model that dismisses many studies at the cost of missed cancers is clinically unacceptable.

Previous multi-center studies have demonstrated that mammography AI performance varies across scanners, patient populations, and calibration cohorts (6–10). Commercial and open-source benchmarks have primarily emphasized discrimination metrics such as the area under the receiver operating characteristic curve (AUROC), or have evaluated operating points recalibrated using target-site data (8–10). Less is known about how fundamentally different model families—ranging from vision-language backbones and self-supervised transformers to pretrained specialist architectures—behave when decision thresholds are selected strictly from a single source dataset and transferred unchanged to an external screening population.

We investigated whether existing mammography AI models can reliably dismiss noncancer examinations in unseen hospitals without target-site threshold recalibration. We evaluated six primary model configurations and four expanded configurations using frozen thresholds calibrated solely on the Radiological Society of North America (RSNA) Screening Mammography dataset (11,12). Our primary external evaluation tested matched four-view examinations from the Canadian Northern Lights Breast Screening (NLBS) cohort (13), supplemented by secondary stress tests across diagnostic, tertiary-oncology, and legacy digitized-film cohorts from four additional countries (14–18). We hypothesized that high source or external AUROC would not guarantee preservation of high-sensitivity operating points after cross-hospital transfer, and that distinct model families would exhibit different trade-offs and missed-cancer patterns.

---

## Materials and Methods

### Study Design and Datasets

This retrospective multi-cohort study used de-identified public mammography datasets; institutional review board approval and informed consent were governed by original dataset releases ([Author Confirmation: local IRB exemption status]). The RSNA Screening Mammography Breast Cancer Detection dataset (54,706 images; 11,913 patients, United States and Australia) served solely as the source dataset for training, fine-tuning, and threshold calibration (11,12).

The primary external population-screening cohort was Canadian NLBS (26,988 Digital Imaging and Communications in Medicine [DICOM] images) (13). Four non-screening datasets served as secondary stress tests: Chinese Mammography Database (CMMD; diagnostic; 5,202 images) (14), LUMINA from Turkey (diagnostic; 468 examinations) (15), Indian Mammography DataBase (IMDB; tertiary oncology/diagnostic; 12,674 images) (16), and United Kingdom Mammographic Image Analysis Society (MIAS; digitized screen-film; 322 images) (17,18). Cohorts were never pooled.

### Cohort Construction and Eligibility

RSNA patients were partitioned at the patient level into training (`8,339` patients; `340` cancers), training-calibration (`1,192` patients; `49` cancers), and held-out validation-calibration (`val_calib`, `2,382` patients; `97` cancers) sets. In NLBS, `5,997` case folders expanded to `6,430` folder-study pairs and deduplicated to `6,359` unique `StudyInstanceUID` examinations (`151` cancer-positive). Union-Find linkage across shared identifiers yielded `5,942` connected patient-like clusters (`149` positive clusters), because unlinked repeat visits could not be excluded where `PatientID` and examination dates were redacted. Requiring all four standard views (bilateral craniocaudal and mediolateral oblique) yielded the primary NLBS cohort of `6,184` examinations (`5,868` clusters; `151` cancers; `6,033` noncancer examinations).

In CMMD, `1,775` examinations (`1,310` positive) yielded `826` four-view examinations (`765` positive, `61` benign). LUMINA (`468` examinations; `218` positive) lacked usable four-view normal/cancer pairs for four-view-only models. In IMDB, `1,665` matched four-view full-field digital mammography (FFDM) examinations were partitioned into strict pathology-confirmed Analysis A (`284` examinations; `252` malignant, `32` benign) and exploratory original-label Analysis B (`1,663` examinations after excluding two ambiguous cases; `1,379` of `1,411` noncancer labels lacked longitudinal follow-up). Releases `r1` (`304` examinations) and `r2` (`1,361` examinations) were analyzed separately and combined because `582` numeric patient-identifier collisions prevented verifying cross-release independence. MIAS comprised `161` bilateral mediolateral oblique pairs (`52` malignant, `56` benign, `53` normal) with zero craniocaudal views, excluding four-view-only models.

### Model Configurations and Provenance

Six primary configurations spanned two strata (Table 2). Stratum A comprised four RSNA-supervised models: Mammo-CLIP EfficientNet-B5 trained with binary cross-entropy (`ce_b5`) (19); an independent PyTorch implementation of Mammo-CLIP EfficientNet-B5 trained with focal and dynamic dismissal losses (`trust_b5`) (20), evaluated strictly without target labels rather than the original authors' target-recalibrated protocol; a frozen DINOv2 ViT-S/14 backbone with an RSNA-trained linear head (`dinov2_rsna`) (21); and an ImageNet-initialized ResNet-50 fine-tuned on RSNA (`resnet50_rsna`) (22). Stratum B comprised two original New York University (NYU)–pretrained specialist models without RSNA training: Globally-Aware Multiple Instance Classifier (`gmic_pretrained`) (23) and a single-checkpoint NYU Four-View convolutional network (`nyu_fourview_pretrained`, rather than the published 100-model ensemble) (24).

Three post-hoc expanded experiments evaluated: Experiment 1, RSNA-fine-tuned GMIC (`gmic_rsna_finetuned`) and NYU Four-View (`nyu_fourview_rsna_finetuned`); Experiment 2, threshold-independent discrimination of four original pretrained models (`gmic_pretrained`, `glam_pretrained` [25], `nyu_fourview_pretrained`, `end2end_cbis_ddsm` [26]); and Experiment 3, the six RSNA-supervised or fine-tuned models across CMMD, LUMINA, IMDB, and MIAS. All RSNA-supervised models used a single training seed (`seed = 42`).

### Preprocessing, Threshold Selection, and Locking

Images were preprocessed according to each model's native specification (`1520x912` for Mammo-CLIP, `518x518` for DINOv2, `854x512` for ResNet-50, `2944x1920` for GMIC, and `2677x1942`/`2974x1748` for NYU Four-View; MIAS landscape films were rotated 90 degrees upright). Single-view models aggregated image scores to examination level using the maximum score; NYU Four-View averaged left and right breast predictions via `max(L, R)`.

Source operating thresholds targeting `98%` (primary) and `95%` (secondary) empirical cancer sensitivity were selected using full RSNA `val_calib` (`97` cancers) and frozen before external evaluation. Source-side performance was estimated using two-fold patient-disjoint cross-fitting within `val_calib`. Examinations scoring below threshold were classified as proposed dismissals; those at or above threshold were retained for radiologist review. All model checkpoints and external examination-level predictions were cryptographically hashed (SHA-256) prior to joining protected target outcome labels.

### Statistical Analysis

We evaluated AUROC, area under the precision-recall curve (AUPRC), sensitivity (`TP/[TP+FN]`), specificity (`TN/[TN+FP]`, representing correct noncancer dismissal), overall dismissal (`[TN+FN]/N`), missed cancers (`FN`), and one-sided 99% Clopper-Pearson upper bounds on cancer prevalence among dismissed examinations (27). External 95% confidence intervals (CIs) were computed via 2,000-replicate cluster bootstrap resampling over `split_cluster_id`, conditional on the frozen source thresholds. Paired model differences in AUROC and sensitivity were assessed using cluster bootstrap CIs and exact McNemar tests. Missed-cancer overlap was quantified using pairwise Jaccard similarity. Score-distribution shifts (`NLBS - RSNA`) were assessed via class-wise median shifts and two-sample Kolmogorov-Smirnov tests. Sensitivity analyses evaluated the full NLBS cohort (`N = 6,359`) and cluster-collapsed units (`N = 5,868`). Study reporting followed CLAIM 2024 and STARD-AI 2025 guidelines (28,29). Analyses were performed using Python ([Author Confirmation: exact Python/SciPy versions and multiplicity-adjustment policy]).

---

## Results

### Cohort Characteristics and Source Calibration

Dataset characteristics are summarized in Table 1. On RSNA `val_calib` (`2,382` patients; `97` cancers), two-fold out-of-fold AUROC ranged from `0.6302` (`dinov2_rsna`) to `0.8301` (`gmic_pretrained`) among primary models and reached `0.8570` for `gmic_rsna_finetuned` (Supplementary Table S1). Frozen RSNA 98% sensitivity thresholds were `0.096193` (`ce_b5`), `0.179548` (`trust_b5`), `0.183436` (`dinov2_rsna`), `0.000993` (`resnet50_rsna`), `0.028874` (`gmic_pretrained`), `0.021428` (`nyu_fourview_pretrained`), `0.130208` (`gmic_rsna_finetuned`), and `0.047732` (`nyu_fourview_rsna_finetuned`).

### Primary Six-Model NLBS Evaluation

Figure 1 illustrates the study workflow and NLBS record linkage. On the primary NLBS four-view cohort (`6,184` examinations; `151` cancers; `6,033` noncancer examinations), no primary model achieved both 98% cancer sensitivity and substantial noncancer dismissal (Table 3, Figure 2). Only two models met or exceeded the 98% sensitivity target: `nyu_fourview_pretrained` detected `151` of `151` cancers (`100.00%`; 95% CI: `100.00%, 100.00%`) but dismissed only `120` of `6,184` examinations (`1.94%`; specificity, `1.99%` [`120/6,033`]), whereas `dinov2_rsna` detected `148` of `151` cancers (`98.01%`; 95% CI: `95.45%, 100.00%`) while dismissing `598` examinations (`9.67%`; specificity, `9.86%` [`595/6,033`]).

Conversely, `gmic_pretrained` achieved the highest primary AUROC (`0.8541`; 95% CI: `0.8187, 0.8874`) and AUPRC (`0.3437`; 95% CI: `0.2660, 0.4240`) and dismissed `1,501` examinations (`24.27%`; specificity, `24.81%`), but missed `4` of `151` cancers (`97.35%` sensitivity). `resnet50_rsna` also achieved `97.35%` sensitivity (`147/151`; `4` missed) with `5.35%` dismissal (`331/6,184`). `ce_b5` and `trust_b5` dismissed `30.48%` (`1,885/6,184`) and `39.57%` (`2,447/6,184`) of examinations, respectively, but sensitivity dropped to `90.07%` (`136/151`; `15` missed) and `84.77%` (`128/151`; `23` missed). Figure 3 separates correctly dismissed noncancer examinations from missed cancers. Results were consistent across the full view-agnostic cohort (`N = 6,359`) and cluster-collapsed units (`N = 5,868`, `149` positive clusters) (Supplementary Table S2).

### Source-to-Target Differences and Score Shifts

Comparing RSNA out-of-fold estimates with NLBS external performance revealed divergent threshold transfer (Figure 4, Figure 5). `ce_b5` and `trust_b5` exhibited pronounced downward score shifts on NLBS (positive median shifts of `-0.2365` and `-0.1991`; Kolmogorov-Smirnov `D = 0.5538` and `0.5649`, both `P < 10^-16`), explaining why large numbers of cancers fell below their frozen thresholds (Supplementary Figure S6). In contrast, `nyu_fourview_pretrained` showed near-zero score shift (`-0.0040`; `P = 0.94`), and `gmic_pretrained` showed an upward positive median shift (`+0.1440`).

### Training-Regime, Cross-Model, and Pretrained Strategy Analyses

#### Within-architecture training-regime comparisons

In Experiment 1 (Table 4, Supplementary Figure S2), RSNA fine-tuning of GMIC slightly increased NLBS AUROC (`0.8541` to `0.8624`; 95% CI: `0.8273, 0.8954`) and overall dismissal (`24.27%` [`1,501/6,184`] to `33.15%` [`2,050/6,184`]), but reduced sensitivity from `97.35%` (`4` missed) to `96.03%` (`145/151`; `6` missed). Fine-tuning the NYU Four-View head slightly lowered AUROC (`0.7925` to `0.7846`) and raised dismissal (`1.94%` to `14.68%` [`908/6,184`]), while reducing sensitivity from `100.00%` (`0` missed) to `96.69%` (`146/151`; `5` missed). These retrospective single-checkpoint comparisons show that source fine-tuning altered operating-point calibration at the expense of additional missed cancers.

#### Cross-model paired contrasts and missed-cancer overlap

On NLBS (`N = 6,184`), `ce_b5` outperformed `trust_b5` on the same Mammo-CLIP backbone by `+0.0048` AUROC (95% CI: `+0.0005, +0.0090`) and `+5.28` percentage points sensitivity (`90.07%` vs `84.77%`; McNemar `P = 0.0078`, retaining `8` cancers missed by `trust_b5` with `0` vice versa), while dismissing `9.10` percentage points fewer examinations (Table 4). `gmic_pretrained` exceeded `ce_b5` by `+0.1452` AUROC (`P = 0.0074` for sensitivity) and `nyu_fourview_pretrained` by `+0.0613` AUROC (sensitivity difference `-2.63` percentage points, McNemar `P = 0.125`).

Of `151` NLBS cancers, `121` (`80.13%`) were retained by all six primary models and `30` (`19.87%`) were missed by at least one model (Supplementary Figure S5). `ce_b5` and `trust_b5` showed high error overlap (Jaccard similarity, `0.652` at 98% and `0.903` at 95% thresholds). Conversely, the `3` cancers missed by `dinov2_rsna` were completely disjoint from all other models' misses (Jaccard, `0.000`), and `gmic_pretrained`'s `4` misses were disjoint from `dinov2_rsna` and `resnet50_rsna`.

#### Threshold-independent pretrained comparisons

In Experiment 2 (Category C on NLBS, `N = 6,184`), NYU-pretrained architectures achieved substantially higher discrimination than the CBIS-DDSM digitized-film CNN (`end2end_cbis_ddsm` AUROC, `0.5292` [95% CI: `0.4796, 0.5783`]): `gmic_pretrained` (`0.8541`; difference `+0.3249`), `glam_pretrained` (`0.8006` [95% CI: `0.7613, 0.8371]`), and `nyu_fourview_pretrained` (`0.7925`) (Supplementary Table S3, Supplementary Figure S4).

### Secondary External Stress Tests and Failure Mechanisms

Across the four non-screening cohorts, models exhibited three distinct failure patterns (Figure 6, Supplementary Tables S4–S7). First, **downward score shift** occurred on CMMD (`N = 826` four-view; `765` cancers), where `ce_b5` and `trust_b5` dropped to `48.76%` (`373/765`; `392` missed) and `45.36%` (`347/765`; `418` missed) sensitivity despite moderate AUROC (`0.6414` and `0.6474`); `gmic_rsna_finetuned` achieved `0.7059` AUROC (`96.86%` sensitivity) on CMMD and `0.7426` AUROC (`93.58%` sensitivity) on LUMINA (`N = 468`).

Second, **clinical-spectrum collapse with upward score shift** occurred on IMDB (`1,665` four-view FFDM examinations, dominated by prior-cancer follow-up). All six models collapsed to near-chance discrimination in both strict pathology-confirmed Analysis A (`N = 284`; AUROC, `0.5035–0.5515`; `r2` `N = 223`, `0.5040–0.5632`) and exploratory Analysis B (`N = 1,663`; AUROC, `0.5102–0.5444`), while scoring post-treatment examinations high (`nyu_fourview_rsna_finetuned` flagged `99.22%` of examinations, `0.85%` apparent specificity).

Third, **legacy-film domain collapse** occurred on MIAS (`161` digitized film pairs; `52` cancers). All five eligible models collapsed to near-chance AUROC (`0.4486–0.5567`), and `dinov2_rsna` and `gmic_rsna_finetuned` inverted below frozen thresholds, missing `48` of `52` (`7.69%` sensitivity) and `44` of `52` (`15.38%` sensitivity) cancers.

---

## Discussion

In this retrospective multi-cohort evaluation, mammography AI models calibrated to high sensitivity on a single source dataset failed to reliably preserve both high cancer sensitivity and meaningful noncancer dismissal when applied unchanged to an unseen Canadian screening population. Across six primary configurations on NLBS, models separated into two unsatisfactory regimes: models that preserved near-target sensitivity (`nyu_fourview_pretrained` at `100.00%` and `dinov2_rsna` at `98.01%`) dismissed fewer than `10%` of examinations, whereas models that dismissed `24%–40%` of examinations (`gmic_pretrained`, `ce_b5`, `trust_b5`) fell below the `98%` sensitivity target and missed between `4` and `23` of `151` cancers.

Clinically, these findings show why overall dismissal rate and AUROC cannot be evaluated in isolation from cancer sensitivity at a fixed operating point. A `39.57%` overall dismissal rate for `trust_b5` would appear attractive for workload reduction, yet missing `23` of `151` cancers (`84.77%` sensitivity) is incompatible with safe screening triage. Conversely, `gmic_pretrained` achieved strong discrimination (`0.8541` AUROC) but still missed four cancers at its frozen RSNA cutoff. High ranking ability therefore does not guarantee threshold transportability across hospitals.

Our training-regime and cross-model analyses clarify how model design shapes these trade-offs. Fine-tuning pretrained NYU specialists on RSNA improved source AUROC and raised NLBS dismissal, but reduced NLBS sensitivity in both GMIC (`97.35%` to `96.03%`) and NYU Four-View (`100.00%` to `96.69%`). Source fine-tuning thus shifted operating-point calibration without guaranteeing safer external rule-out. On the shared Mammo-CLIP backbone, adding focal and dynamic dismissal losses (`trust_b5`) did not improve external sensitivity over ordinary binary cross-entropy (`ce_b5`), which retained eight more cancers at the 98% threshold. Meanwhile, missed-cancer overlap analysis showed that while `ce_b5` and `trust_b5` failed largely on the same cases, `dinov2_rsna` and `gmic_pretrained` missed completely disjoint cancers, indicating that distinct architectures make different errors—though whether ensembling would improve safety remains untested.

Secondary stress tests across four additional countries demonstrated that external failure mechanisms are context-dependent. On biopsy-enriched CMMD, downward score shifts caused `ce_b5` and `trust_b5` to miss roughly half of all cancers at frozen thresholds. On Indian tertiary-oncology FFDM examinations (IMDB), where most studies represented prior-cancer follow-up, all models lost discrimination and flagged nearly all post-treatment breasts as suspicious. On legacy digitized film (MIAS), FFDM-trained models collapsed to near-chance ranking and inverted below source thresholds.

Our results align with and extend recent external validation studies. Schurz et al. (6) demonstrated that calibration-population mismatch degrades mammography AI operating points, and Lotter et al. (7) showed that acquisition parameters alter AI sensitivity and specificity. Graham-Knight et al. (5) evaluated a commercial algorithm on Canadian screening mammograms, while Rothwell et al. (8) benchmarked eight commercial models for low-suspicion triage in the United Kingdom. Unlike studies relying on target-site recalibration (20), proprietary commercial cutoffs (8), or discrimination-only multi-dataset benchmarks (9,10), our study isolates source-only `98%` sensitivity thresholds transferred zero-label to an external screening cohort, paired with within-architecture fine-tuning and multi-country failure-mode stress tests.

Several limitations must be acknowledged. First, NLBS is our only external population-screening cohort; CMMD, LUMINA, IMDB, and MIAS are diagnostic, tertiary-oncology, or legacy-film stress tests and do not support screening-triage claims. Second, the study is retrospective, and later experiments were post-hoc extensions triggered after observing initial NLBS results, although target outcomes remained strictly excluded from training, checkpoint selection, and threshold calibration via cryptographic pre-join locks. Third, RSNA-supervised models used a single training seed, `trust_b5` is an independent implementation rather than the authors' target-recalibrated protocol (20), and `nyu_fourview_pretrained` used a single public checkpoint rather than the full 100-model ensemble (24). Fourth, incomplete component ablations—such as multi-seed repetitions, controlled loss ablations across all architectures, and leave-one-site-out RSNA splits—were not performed. Fifth, external CIs are conditional on frozen source thresholds and do not propagate finite-sample threshold estimation uncertainty from RSNA (`97` cancers), and multiplicity adjustments across paired contrasts were not applied. Finally, IMDB lacked longitudinal follow-up for `97.7%` of noncancer labels and contained cross-release identifier collisions, MIAS lacked craniocaudal views, and no prospective reader study was conducted.

In conclusion, high discrimination alone is insufficient to establish that a mammography AI model can reliably dismiss noncancer examinations in an unseen screening setting. Both cancer sensitivity and correct noncancer dismissal must be evaluated using externally tested, clinically meaningful operating points before considering triage deployment.

---

## Acknowledgments

*[Anonymized for peer review; Author Confirmation required for dataset acknowledgments and compute/grant support.]*

---

## References

1. Bray F, Laversanne M, Sung H, et al. Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. *CA Cancer J Clin*. 2024;74(3):229–263. doi:10.3322/caac.21834
2. Dembrower K, Wåhlin E, Liu Y, et al. Effect of artificial intelligence-based triaging of breast cancer screening mammograms on cancer detection and radiologist workload: a retrospective simulation study. *Lancet Digit Health*. 2020;2(9):e468–e474. doi:10.1016/S2589-7500(20)30185-0
3. Gommers J, Hernström V, Josefsson V, et al. Interval cancer, sensitivity, and specificity comparing AI-supported mammography screening with standard double reading without AI in the MASAI study: a randomised, controlled, non-inferiority, single-blinded, population-based, screening-accuracy trial. *Lancet*. 2026;407(10527):505–514. doi:10.1016/S0140-6736(25)02464-X
4. Tourasse C, Mesurolle B, Ottavy M, Soler-Michel P, Taourel P. AI as a safety net reader for mammograms classified as normal or benign in the French screening program. *Radiol Artif Intell*. 2026;8(4):e250989. doi:10.1148/ryai.250989
5. Graham-Knight JB, Liang P, Lin W, et al. External testing of a commercial AI algorithm for breast cancer detection at screening mammography. *Radiol Artif Intell*. 2025;7(3):e240287. doi:10.1148/ryai.240287
6. Schurz H, Strand F, et al. Simulating mismatch between calibration and target population in AI for mammography: the retrospective VAIB study. *NPJ Digit Med*. 2025;8:259. doi:10.1038/s41746-025-01623-0
7. Lotter W, Hippe DS, Oshiro T, et al. Influence of mammography acquisition parameters on AI and radiologist interpretive performance. *Radiol Artif Intell*. 2025;7(6):e240861. doi:10.1148/ryai.240861
8. Rothwell J, Hickman SE, Payne NR, Kaggie JD, Kilburn-Toppin F, Gilbert FJ. Independent evaluation of eight deep learning breast cancer detection algorithms as a second reader and for triage in a UK breast screening cohort. *Eur Radiol*. 2026. doi:10.1007/s00330-026-12997-4
9. Chłędowski J, Stadnick B, Witowski J, et al. Meta-repository of screening mammography classifiers. *Stud Health Technol Inform*. 2025;329:1884–1885. doi:10.3233/SHTI251263
10. Gabbualoy S, Phasukkit P, Tungjitkusolmun S. Cross-sensor and cross-population generalization of deep learning models for digital mammography: a controlled four-country benchmark of five backbone architectures with statistical significance testing. *Sensors*. 2026;26(12):3911. doi:10.3390/s26123911
11. Trivedi HM, Vazirabad M, Kitamura FC, Chen Y, Frazer H. Open-source dataset for the RSNA Screening Mammography Cancer Detection Challenge. *Radiol Artif Intell*. 2026;8(2):e250375. doi:10.1148/ryai.250375
12. Radiological Society of North America. RSNA Screening Mammography Breast Cancer Detection (RSNA-SMBC) Dataset. 2024. doi:10.1148/dataset.smbc.2024
13. Kendall E, et al. Full field digital mammography dataset from a population screening program. *Sci Data*. 2025;12:1479. doi:10.1038/s41597-025-05866-0
14. Cui C, Li L, Cai H, et al. The Chinese Mammography Database (CMMD): an online mammography database with biopsy confirmed types for machine diagnosis of breast. The Cancer Imaging Archive; 2021. doi:10.7937/tcia.eqde-4b16
15. Pan H, Bagci U, et al. LUMINA: a multi-vendor mammography benchmark with energy harmonization protocol. *Proc IEEE/CVF Conf Comput Vis Pattern Recognit (CVPR)*. 2026.
16. Nagpal OS, Holla V, Chaturvedi K, Rangarajan K, et al. The Indian Mammography DataBase (IMDB): a versioned open mammography resource from a screening-naive Indian population for artificial intelligence research. *Mach Learn Biomed Imaging (MELBA)*. 2026. doi:10.59275/j.melba.2026-bd61
17. Suckling J, Parker J, Dance DR, et al. The Mammographic Image Analysis Society digital mammogram database. *Excerpta Medica Int Congr Ser*. 1994;1069:375–378.
18. Suckling J, Parker J, Dance DR, et al. The Mammographic Image Analysis Society (MIAS) Database of Digital Mammograms (Version 1.21). Apollo - University of Cambridge Repository. doi:10.17863/CAM.105113
19. Ghosh S, Poynton CB, Visweswaran S, Batmanghelich K. Mammo-CLIP: a vision language foundation model to enhance data efficiency and robustness in mammography. *Lect Notes Comput Sci*. 2024;15012:632–642. doi:10.1007/978-3-031-72390-2_59
20. Shafie P, Hamilton M, Kendall E, Doyle G, Meruvia Pastor O. TRUST: threshold-recalibrated uncertainty-safe training for certified dismissal in breast cancer screening. *arXiv* preprint arXiv:2609.00300. 2026.
21. Oquab M, Darcet T, Moutakanni T, et al. DINOv2: learning robust visual features without supervision. *Trans Mach Learn Res*. 2024. https://arxiv.org/abs/2304.07193
22. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *Proc IEEE Conf Comput Vis Pattern Recognit (CVPR)*. 2016:770–778. doi:10.1109/CVPR.2016.90
23. Shen Y, Wu N, Phang J, et al. An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization. *Med Image Anal*. 2021;68:101908. doi:10.1016/j.media.2020.101908
24. Wu N, Phang J, Park J, et al. Deep neural networks improve radiologists' performance in breast cancer screening. *IEEE Trans Med Imaging*. 2020;39(4):1184–1194. doi:10.1109/TMI.2019.2945514
25. Liu K, Shen Y, Wu N, et al. Weakly-supervised high-resolution segmentation of mammography images for breast cancer diagnosis. *Proc Mach Learn Res*. 2021;143:451–472.
26. Shen L, Margolies LR, Rothstein JH, Fluder E, McBride R, Sieh W. Deep learning to improve breast cancer detection on screening mammography. *Sci Rep*. 2019;9:12495. doi:10.1038/s41598-019-48995-4
27. Clopper CJ, Pearson ES. The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*. 1934;26(4):404–413. doi:10.1093/biomet/26.4.404
28. Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. *Radiol Artif Intell*. 2024;6(4):e240300. doi:10.1148/ryai.240300
29. Sounderajah V, Guni A, Liu X, et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nat Med*. 2025;31(10):3283–3289. doi:10.1038/s41591-025-03953-8

---

## Figure Legends

**Figure 1.** Study design and Northern Lights Breast Screening (NLBS) cohort construction. **(A)** Mammography artificial intelligence (AI) configurations were trained or obtained as specified, and model-specific thresholds targeting 98% and 95% sensitivity were selected using Radiological Society of North America (RSNA) source labels only. Predictions were locked before NLBS outcome joining; target cancer labels were not used for model training, checkpoint selection, or threshold calibration. **(B)** NLBS record linkage distinguishes Digital Imaging and Communications in Medicine (DICOM) images, `StudyInstanceUID` examinations, connected patient-like clusters, and matched four-view examination units. The primary cohort comprised 6,184 examination units from 5,868 clusters, including 151 cancer-positive examinations (149 positive clusters).

**Figure 2.** Cancer sensitivity versus correct noncancer dismissal on the NLBS four-view cohort (`N = 6,184`; 151 cancers) at frozen RSNA 98% sensitivity thresholds. Each point represents one model configuration. The horizontal dashed line marks 98% observed target sensitivity. The x-axis shows specificity (`TN / 6,033`), representing the proportion of noncancer examinations correctly dismissed, rather than overall dismissal rate. Bubble size represents area under the receiver operating characteristic curve (AUROC).

**Figure 3.** Composition of examinations falling below each model's frozen RSNA 98% threshold on NLBS (`N = 6,184`). Bars separate noncancer examinations correctly dismissed (true negatives [TN]) from cancer-positive examinations incorrectly dismissed (false negatives [FN]). Total bar length represents the overall number of examinations dismissed.

**Figure 4.** Source-to-target comparison of model sensitivity and discrimination. RSNA two-fold out-of-fold (OOF) source estimates (`N = 2,382`; 97 cancers) are compared descriptively with NLBS external results (`N = 6,184`; 151 cancers). Source thresholds were selected on full RSNA `val_calib` and frozen before NLBS outcome evaluation.

**Figure 5.** Area under the receiver operating characteristic curve (AUROC) for the six primary model configurations on NLBS (`N = 6,184`), with 2,000-replicate cluster bootstrap 95% confidence intervals (CIs). The dashed vertical line indicates chance-level discrimination (0.50).

**Figure 6.** External-cohort discrimination and sensitivity at frozen RSNA 98% thresholds. **(A)** AUROC. **(B)** Cancer sensitivity. NLBS (`N = 6,184`) is the only external population-screening cohort; CMMD (`N = 826` four-view) and LUMINA (`N = 468`) are diagnostic cohorts, IMDB (`N = 223` strict `r2` pathology-confirmed shown in panel; `N = 1,663` exploratory) is a tertiary-oncology/diagnostic cohort with limited negative follow-up, and MIAS (`N = 161` bilateral mediolateral oblique pairs) is a legacy digitized-film stress test. Unavailable model-cohort combinations (NYU Four-View on LUMINA and MIAS) are marked `N/A`. Cohorts are not pooled.

---

## Tables

### Table 1. Dataset and Cohort Characteristics

| Dataset | Country | Clinical Role | Images | Examinations / Pairs | Cancer-Positive | Non-Cancer | Patient-Like Clusters | Study Status | Screening Dismissal Claims Permitted? |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **RSNA** | USA / Australia | Organized screening (source) | 54,706 | 11,913 (`val_calib`: 2,382) | 486 (`val_calib`: 97) | 11,427 (`val_calib`: 2,285) | 11,913 patients | Source training & calibration | No (source only) |
| **NLBS (Full)** | Canada | Provincial screening | 26,988 | 6,359 | 151 | 6,208 | 5,942 (149 pos) | Secondary sensitivity | Yes (view-agnostic only) |
| **NLBS (4-View)** | Canada | Provincial screening | 24,736+ | 6,184 | 151 | 6,033 | 5,868 (149 pos) | **Primary external** | **Yes (ONLY primary screening cohort)** |
| **CMMD (Full / 4-View)** | China | Biopsy-enriched diagnostic | 5,202 | 1,775 / 826 | 1,310 / 765 | 465 / 61 | 1,775 / 826 | Secondary stress test | No |
| **LUMINA** | Turkey | Multi-vendor diagnostic | 1,285 | 468 | 218 | 250 | 468 | Secondary stress test | No |
| **IMDB (4-View FFDM)** | India | Tertiary oncology / diagnostic | 6,660 | 1,665 (A: 284; B: 1,663)* | 252 (1 ambig) | 1,411 (32 path; 1,379 no FU) | 582 ID collisions (`r1`/`r2`) | Secondary stress test | No |
| **MIAS (v1.21)** | UK | Legacy digitized screen-film | 322 | 161 MLO pairs | 52 | 109 (56 benign, 53 normal) | 161 pairs | Secondary stress test | No |

*Note.—*NLBS = Northern Lights Breast Screening; RSNA = Radiological Society of North America; CMMD = Chinese Mammography Database; IMDB = Indian Mammography DataBase; MIAS = Mammographic Image Analysis Society; FFDM = full-field digital mammography; FU = follow-up; MLO = mediolateral oblique. \*IMDB Analysis A (`N = 284`) includes pathology-confirmed cases only; Analysis B (`N = 1,663`) excludes two ambiguous cases.

### Table 2. Model Configurations and Evaluation Protocols

| Model ID | Model Family | Pretraining Source | RSNA Training / Fine-Tuning | RSNA Threshold Calibration | Input Spec & View Aggregation | Experiment Group |
|---|---|---|---|---|---|---|
| `ce_b5` | Mammo-CLIP EffNet-B5 | UPMC Mammo-CLIP | Full RSNA `train` (BCE) | Yes (`val_calib`) | 1520x912; exam `max` | Primary (Stratum A) + Exp 3 |
| `trust_b5` | Mammo-CLIP EffNet-B5 | UPMC Mammo-CLIP | Full RSNA `train` (Focal + Dynamic Dismissal) | Yes (`val_calib`) | 1520x912; exam `max` | Primary (Stratum A) + Exp 3 |
| `dinov2_rsna` | DINOv2 ViT-S/14 | LVD-142M (frozen) | RSNA `train` linear head (BCE) | Yes (`val_calib`) | 518x518; exam `max` | Primary (Stratum A) + Exp 3 |
| `resnet50_rsna` | ResNet-50 | ImageNet-1K | Full RSNA `train` fine-tune (BCE) | Yes (`val_calib`) | 854x512; exam `max` | Primary (Stratum A) + Exp 3 |
| `gmic_pretrained` | GMIC (ResNet-18) | NYU (229,426 exams) | None | Primary only (Cat C in Exp 2) | 2944x1920; exam `max` | Primary (Stratum B) + Exp 2 |
| `nyu_fourview_pretrained` | NYU Four-View CNN | NYU (229,426 exams) | None | Primary only (Cat C in Exp 2) | 2677x1942 / 2974x1748; `max(L, R)` | Primary (Stratum B) + Exp 2 |
| `gmic_rsna_finetuned` | GMIC (ResNet-18) | NYU (229,426 exams) | Partial RSNA `train` fine-tune | Yes (`val_calib`) | 2944x1920; exam `max` | Exp 1 + Exp 3 |
| `nyu_fourview_rsna_finetuned` | NYU Four-View CNN | NYU (229,426 exams) | Head-only RSNA `train` fine-tune | Yes (`val_calib`) | 2677x1942 / 2974x1748; `max(L, R)` | Exp 1 + Exp 3 |
| `glam_pretrained` | NYU GLAM | NYU (2010–2017) | None | None (Category C) | 1152x896; exam `max` | Exp 2 |
| `end2end_cbis_ddsm` | Shen End2End ResNet-50 | CBIS-DDSM (film) | None | None (Category C) | 1152x896; exam `max` | Exp 2 |

*Note.—*BCE = binary cross-entropy; Cat C = Category C (threshold-independent AUROC/AUPRC only); EffNet = EfficientNet; Exp = Experiment; GMIC = Globally-Aware Multiple Instance Classifier; NYU = New York University; UPMC = University of Pittsburgh Medical Center.

### Table 3. Primary NLBS Four-View Six-Model Results at Frozen RSNA 98% Sensitivity Thresholds (`N = 6,184`; 151 Cancers, 6,033 Non-Cancer)

| Model | AUROC (95% CI) | AUPRC (95% CI) | TP / FN / TN / FP | Sensitivity, % (95% CI) | Specificity, % | Overall Dismissal, % | Missed Cancers | CP99 UB, % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ce_b5` | 0.7089 (0.6668, 0.7463) | 0.0548 (0.0418, 0.0764) | 136 / 15 / 1,870 / 4,163 | 90.07 (85.00, 94.33) | 31.00 | 30.48 | 15 | 1.41 |
| `trust_b5` | 0.7040 (0.6617, 0.7423) | 0.0539 (0.0409, 0.0747) | 128 / 23 / 2,424 / 3,609 | 84.77 (78.72, 90.23) | 40.18 | 39.57 | 23 | 1.50 |
| `dinov2_rsna` | 0.6299 (0.5861, 0.6710) | 0.0425 (0.0320, 0.0628) | 148 / 3 / 595 / 5,438 | 98.01 (95.45, 100.00) | 9.86 | 9.67 | 3 | 1.67 |
| `resnet50_rsna` | 0.6452 (0.5935, 0.6941) | 0.1039 (0.0656, 0.1597) | 147 / 4 / 327 / 5,706 | 97.35 (94.48, 99.38) | 5.42 | 5.35 | 4 | 3.47 |
| `gmic_pretrained` | 0.8541 (0.8187, 0.8874) | 0.3437 (0.2660, 0.4240) | 147 / 4 / 1,497 / 4,536 | 97.35 (94.44, 99.39) | 24.81 | 24.27 | 4 | 0.77 |
| `nyu_fourview_pretrained` | 0.7925 (0.7551, 0.8280) | 0.1490 (0.1066, 0.2118) | 151 / 0 / 120 / 5,913 | 100.00 (100.00, 100.00) | 1.99 | 1.94 | 0 | 3.76 |

*Note.—*CIs are 2,000-replicate cluster bootstrap intervals over `split_cluster_id` (`5,868` clusters), conditional on frozen RSNA `val_calib` thresholds. Specificity = `TN / 6,033`; Overall Dismissal = `(TN + FN) / 6,184`. CP99 UB = one-sided 99% Clopper-Pearson upper bound on cancer prevalence among dismissed examinations.

### Table 4. Core Training-Regime, Paired Cross-Model, and Pretrained Strategy Comparisons on NLBS (`N = 6,184`)

| Panel & Comparison | AUROC (95% CI) or ΔAUROC | AUPRC | Sensitivity, % (Missed) or ΔSens | Specificity, % | Overall Dismissal, % | Key Finding / P Value |
|---|---|---|---|---|---|---|
| **Panel A: Within-Architecture RSNA Fine-Tuning (Exp 1)** | | | | | | |
| `gmic_pretrained` vs `gmic_rsna_finetuned` | 0.8541 vs 0.8624 | 0.3437 vs 0.3345 | 97.35% (4) vs 96.03% (6) | 24.81 vs 33.88 | 24.27 vs 33.15 | +8.88 pp dismissal, +2 missed cancers |
| `nyu_fourview_pretrained` vs `nyu_fourview_rsna_finetuned` | 0.7925 vs 0.7846 | 0.1490 vs 0.1599 | 100.00% (0) vs 96.69% (5) | 1.99 vs 14.97 | 1.94 vs 14.68 | +12.74 pp dismissal, +5 missed cancers |
| **Panel B: Paired Cross-Model Contrasts (Frozen 98%)** | | | | | | |
| `ce_b5` minus `trust_b5` (same backbone) | +0.0048 (+0.0005, +0.0090) | — | +5.28 pp (+1.90, +9.15) | — | -9.10 pp | McNemar `P = 0.0078` (8 vs 0 retained); Jaccard 0.652 |
| `ce_b5` minus `gmic_pretrained` | -0.1452 (-0.1866, -0.1014) | — | -7.25 pp (-12.27, -2.61) | — | +6.20 pp | McNemar `P = 0.0074` |
| `gmic_pretrained` minus `nyu_fourview_pretrained` | +0.0613 (+0.0264, +0.0971) | — | -2.63 pp (-5.56, -0.61) | — | +22.32 pp | McNemar `P = 0.125`; disjoint DINOv2 misses (Jaccard 0.000) |
| **Panel C: Threshold-Independent Pretrained (Exp 2, Cat C)** | | | | | | |
| `gmic_pretrained` / `glam_pretrained` | 0.8541 / 0.8006 | 0.3437 / 0.1163 | N/A | N/A | N/A | `gmic - glam` ΔAUROC = +0.0535 (+0.0257, +0.0801) |
| `nyu_fourview_pretrained` / `end2end_cbis_ddsm` | 0.7925 / 0.5292 | 0.1490 / 0.0446 | N/A | N/A | N/A | `gmic - end2end` ΔAUROC = +0.3249 (+0.2653, +0.3823) |

*Note.—*Exp = Experiment; Cat C = Category C (no RSNA calibration or arbitrary 0.5 cutoff applied); N/A = not applicable; pp = percentage points.
