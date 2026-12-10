# Paper 1 — Full Manuscript Draft (v2.1)

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Governing Research Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Anonymized Abbreviated Title Page

**Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort

**Short Running Title:** External Evaluation of Source-Calibrated Mammography AI

**Article Type:** Original Research

**Summary Statement:** Across 6,184 Canadian screening mammograms, no source-calibrated artificial intelligence model paired 98% sensitivity with high noncancer dismissal, while diagnostic, oncology, and digitized-film stress tests showed context-dependent failures. *(243 characters, no abbreviations)*

**Key Points:**
- Across 6,184 four-view NL-Breast-Screening examinations (151 cancers), only two of six source-calibrated models achieved at least 98% sensitivity (NYU Four-View: 100.00%, 1.94% dismissal; DINOv2 RSNA: 98.01%, 9.67% dismissal), whereas models dismissing 24%–40% missed 4–23 cancers.
- High discrimination did not ensure threshold transportability: pretrained GMIC achieved an area under the receiver operating characteristic curve (AUROC) of 0.8541 yet missed four cancers (97.35% sensitivity) at its frozen source threshold, and source fine-tuning increased dismissal at the cost of additional missed cancers.
- External stress tests showed divergent failure patterns: downward score shifts on CMMD, variable ranking on LUMINA, near-chance discrimination with upward score shifts on IMDB, and score collapse on legacy digitized MIAS film.

**Keywords:** Breast cancer screening, Mammography, Artificial intelligence, External validation, Triage

**Abbreviations:**
- AI = artificial intelligence
- AUPRC = area under the precision-recall curve
- AUROC = area under the receiver operating characteristic curve
- BCE = binary cross-entropy
- CI = confidence interval
- FFDM = full-field digital mammography
- GMIC = Globally-Aware Multiple Instance Classifier
- NLBS = NL-Breast-Screening
- NYU = New York University
- RSNA = Radiological Society of North America

---

## Abstract

**Purpose:** To evaluate whether source-calibrated mammography artificial intelligence (AI) models preserve high cancer sensitivity while dismissing noncancer examinations in an unseen screening cohort and secondary cohorts.

**Materials and Methods:** Six primary configurations—four trained or fine-tuned on Radiological Society of North America (RSNA) data (2,382 validation patients; 97 cancers) and two pretrained models—plus four expanded configurations were evaluated retrospectively. Thresholds targeting 98% sensitivity were selected on RSNA and frozen before outcome joining. Primary evaluation used the Canadian NL-Breast-Screening (NLBS) four-view cohort (6,184 examinations; 5,868 clusters; 151 cancers). Secondary cohorts comprised diagnostic (CMMD, 826; LUMINA, 468), tertiary-oncology (IMDB, 1,663), and digitized-film (MIAS, 161) datasets without pooling. Uncertainty used 2,000-replicate cluster bootstrap and exact binomial intervals.

**Results:** On NLBS at frozen 98% thresholds, DINOv2 RSNA achieved 98.01% sensitivity (148/151; 9.67% dismissal; area under the receiver operating characteristic curve [AUROC], 0.6299) and pretrained New York University (NYU) Four-View achieved 100.00% sensitivity (151/151; 1.94% dismissal; AUROC, 0.7925). Pretrained GMIC achieved the highest AUROC (0.8541 [95% confidence interval {CI}: 0.8187, 0.8874]) with 97.35% sensitivity (147/151; 24.27% dismissal). Cross-entropy and TRUST-style EfficientNet-B5 dismissed 30.48% and 39.57% of studies but dropped to 90.07% and 84.77% sensitivity. RSNA fine-tuning of GMIC and NYU increased dismissal (33.15%, 14.68%) but reduced sensitivity (96.03%, 96.69%). Secondary cohorts showed downward score shifts (CMMD sensitivity, 45.36%–48.76%), near-chance IMDB discrimination (AUROC, 0.5035–0.5515), and MIAS collapse (7.69%–15.38% sensitivity).

**Conclusion:** High discrimination alone does not ensure that source-frozen mammography AI thresholds preserve high sensitivity and useful noncancer dismissal in unseen screening settings.

---

## Introduction

Population mammography screening reduces breast cancer mortality, yet radiologists must interpret large volumes of normal examinations to detect a small number of cancers (1). Artificial intelligence (AI) systems have therefore been proposed to triage low-suspicion examinations and potentially dismiss noncancer studies from manual reading (2). Recent randomized and retrospective studies show that AI-supported screening can reduce workload without sacrificing cancer detection when integrated into controlled clinical workflows (3–5).

However, reliable triage requires two distinct capabilities. First, a model must rank cancer-positive examinations above noncancer examinations. Second, when a fixed decision threshold is applied at an unseen hospital, the model must still retain nearly every cancer while dismissing a meaningful share of noncancer examinations. A model that detects every cancer by retaining almost all studies offers little workload relief, whereas a model that dismisses many studies at the cost of missed cancers is clinically unacceptable.

Previous multi-center studies have demonstrated that mammography AI performance varies across scanners, patient populations, and calibration cohorts (6–10). Commercial and open-source benchmarks have primarily emphasized discrimination metrics such as the area under the receiver operating characteristic curve (AUROC), or have evaluated operating points recalibrated using target-site data (8–10). Unlabeled score-alignment methods have also been studied for acquisition shift (11), and the Threshold-Recalibrated Uncertainty-Safe Training (TRUST) preprint evaluated target-labeled threshold recalibration (12). Less is known about how materially different model families—ranging from vision-language backbones and self-supervised transformers to pretrained specialist architectures—behave when decision thresholds are selected strictly from a single source dataset and transferred unchanged to an external screening population.

We investigated whether existing mammography AI models can reliably dismiss noncancer examinations in unseen hospitals without target-site threshold recalibration. We evaluated six primary model configurations and four expanded configurations using frozen thresholds calibrated solely on the Radiological Society of North America (RSNA) Screening Mammography dataset (13,14). Our primary external evaluation tested matched four-view examinations from the Canadian NL-Breast-Screening (NLBS) cohort (15), supplemented by secondary stress tests across diagnostic, tertiary-oncology, and legacy digitized-film cohorts from four additional countries (16–21). We hypothesized that high source or external AUROC would not guarantee preservation of high-sensitivity operating points after cross-hospital transfer, and that distinct model families would exhibit different trade-offs and missed-cancer patterns.

---

## Materials and Methods

### Study Design and Datasets

This retrospective computational study used de-identified public datasets; no prospective radiologist reader study was performed, and all eligible studies were analyzed without a priori power calculation. Original releases had ethical oversight—including Newfoundland and Labrador Health Research Ethics Board approval (reference 2025.020) with consent waiver for NLBS (15)—while institutional secondary-analysis determination remains pending (`[AUTHOR CONFIRMATION REQUIRED]`).

RSNA Screening Mammography data (54,706 images; 11,913 women from the United States [2013–2020] and Australia [2013–2015]; mean age, 58.6 ± 9.9 years [range, 26–89 across 11,905 recorded patients]) served solely as the source dataset (13,14). Canadian NLBS (26,988 Digital Imaging and Communications in Medicine [DICOM] images; exact calendar dates redacted) was the sole external population-screening cohort, with pathology-confirmed cancers and diagnostic workup or follow-up noncancer labels (15). Unpooled secondary stress tests comprised the biopsy-confirmed Chinese Mammography Database (CMMD; 5,202 images) (16,17), Turkish multi-vendor diagnostic LUMINA (468 examinations) (18), Indian Mammography DataBase (IMDB; 12,674 images; pathology-confirmed and unverified noncancer labels) (19), and UK Mammographic Image Analysis Society (MIAS; 322 digitized film images with historical lesion labels) (20,21).

### Cohort Construction and Eligibility

RSNA patients were partitioned into training (`8,339`; `340` cancers), training-calibration (`1,192`; `49` cancers), and validation-calibration (`val_calib`, `2,382`; `97` cancers) sets. In NLBS, `5,997` case folders deduplicated to `6,359` unique `StudyInstanceUID` examinations (`151` cancers) and `5,942` Union-Find patient-like clusters (`149` positive clusters) because redacted `PatientID` and dates precluded excluding unlinked repeats. Excluding `175` incomplete-view studies yielded the primary four-view NLBS cohort (`6,184` examinations; `26,157` images; `5,868` clusters; `151` cancers; `6,033` noncancer; age recorded for `6,030/6,184`, mean `59.8 ± 7.0` years, range `45–83`; sex not stored separately).

CMMD (`1,775` examinations; `1,310` positive) yielded `826` four-view studies (`765` positive, `61` benign). LUMINA (`468`; `218` positive) lacked four-view pairs. IMDB (`1,665` four-view full-field digital mammography [FFDM] studies) was partitioned into pathology-confirmed Analysis A (`284` total: `252` malignant, `32` benign) and exploratory Analysis B (`1,663` excluding two ambiguous cases; `1,379/1,411` noncancer labels lacked adequate follow-up). Releases `r1` (`304`) and `r2` (`1,361`) were analyzed separately plus an exploratory combined analysis because `582` numeric-suffix overlaps (`0` `StudyInstanceUID` overlap, dates neutralized) leave cross-release individual independence unverified. MIAS comprised `161` bilateral mediolateral oblique pairs (`52` malignant, `56` benign, `53` normal; `0` craniocaudal views).

### Model Configurations and Provenance

Six primary configurations spanned two strata (Table 2). Stratum A comprised four RSNA-supervised models (`seed = 42`): Mammo-CLIP EfficientNet-B5 with binary cross-entropy (`ce_b5`) (22); an independent PyTorch Mammo-CLIP EfficientNet-B5 with focal and dynamic dismissal losses (`trust_b5`) (12), evaluated strictly zero-target-label rather than the authors' 20%-target-recalibrated protocol; frozen DINOv2 Vision Transformer (ViT-S/14) with an RSNA-trained linear head (`dinov2_rsna`) (23); and ImageNet-initialized ResNet-50 fine-tuned on RSNA (`resnet50_rsna`) (24). Stratum B comprised two original New York University (NYU)–pretrained models without RSNA training: Globally-Aware Multiple Instance Classifier (`gmic_pretrained`) (25) and single-checkpoint NYU Four-View (`nyu_fourview_pretrained`, not the 100-model ensemble) (26). Post-hoc expanded experiments evaluated RSNA-fine-tuned GMIC and NYU Four-View (Experiment 1), Category C threshold-independent discrimination including Global-Local Activation Maps (GLAM) (27) and End2End Curated Breast Imaging Subset of Digital Database for Screening Mammography (CBIS-DDSM) (28) (Experiment 2), and six RSNA-supervised or fine-tuned models on CMMD, LUMINA, IMDB, and MIAS (Experiment 3).

### Preprocessing, Threshold Selection, and Locking

DICOM images were decoded using Modality and Value-of-Interest lookup tables with `MONOCHROME1` inversion (MIAS rotated 90 degrees upright). Stratum A RSNA-trained models mirrored right breasts, segmented tissue via border-median thresholding and `9x9` closing (`10%` crop margin), quantized to `uint16`, and resized (`1520x912` Mammo-CLIP z-score; `518x518` padded ImageNet-normalized DINOv2; `854x512` ImageNet-normalized ResNet-50), with `0` NLBS crop fallbacks. NYU/GMIC pipelines aligned chest walls (`fliplr`), applied per-image z-score normalization (`2944x1920` GMIC; `2677x1942`/`2974x1748` NYU Four-View, 10-epoch test-time augmentation, `seed=0`), and aggregated via examination maximum or `max(L, R)` (Supplement S1).

Thresholds targeting `98%` (primary) and `95%` (secondary) sensitivity were selected on full RSNA `val_calib` (`97` cancers) using two-fold patient-disjoint cross-fitting for source estimates and frozen before outcome joining via SHA-256 locks. Scores below threshold were proposed dismissals; scores at or above threshold were retained.

### Statistical Analysis

We reported AUROC, area under the precision-recall curve (AUPRC), sensitivity (`TP/[TP+FN]`), specificity (`TN/[TN+FP]`), overall dismissal (`[TN+FN]/N`), false omission rate (`FN/[TN+FN]`), missed cancers (`FN`), and one-sided 99% Clopper-Pearson upper bounds (29). Primary 95% CIs used `2,000`-replicate `split_cluster_id` bootstrap resampling (`seed=42`) conditional on frozen thresholds; sensitivity also used exact Clopper-Pearson 95% CIs, and a two-stage nested bootstrap (`2,000` replicates) propagated RSNA threshold-estimation variance. Paired contrasts used cluster bootstrap CIs and exact McNemar tests with Holm-Bonferroni adjustment across 15 primary pairs (`alpha=0.05`). Overlap used Jaccard similarity; score shifts used median shifts and Kolmogorov-Smirnov tests. Analyses used Python 3.12.10 (`SciPy 1.17.1`, `NumPy 2.5.3`, `scikit-learn 1.9.0`; `[AUTHOR CONFIRMATION REQUIRED]` for external statistical review) following Checklist for Artificial Intelligence in Medical Imaging (CLAIM 2024), Standards for Reporting Diagnostic Accuracy Studies–Artificial Intelligence (STARD-AI 2025), and Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) (30–32).

---

## Results

### Cohort Characteristics and Source Calibration

Dataset characteristics are summarized in Table 1. On RSNA `val_calib` (`2,382` patients; `97` cancers), two-fold out-of-fold AUROC ranged from `0.6302` (`dinov2_rsna`) to `0.8301` (`gmic_pretrained`) among primary models and reached `0.8570` for `gmic_rsna_finetuned` (Supplementary Table S1). Frozen RSNA 98% sensitivity thresholds were `0.096193` (`ce_b5`), `0.179548` (`trust_b5`), `0.183436` (`dinov2_rsna`), `0.000993` (`resnet50_rsna`), `0.028874` (`gmic_pretrained`), `0.021428` (`nyu_fourview_pretrained`), `0.130208` (`gmic_rsna_finetuned`), and `0.047732` (`nyu_fourview_rsna_finetuned`).

### Primary Six-Model NLBS Evaluation

Figure 1 illustrates study design and NLBS linkage. On the primary NLBS four-view cohort (`6,184` examinations; `151` cancers; `6,033` noncancer), models exhibited sharp sensitivity-dismissal trade-offs without preserving a uniform operating point (Table 3, Figure 2). Only two models met the 98% sensitivity target: `nyu_fourview_pretrained` retained `151/151` cancers (`100.00%`; conditional bootstrap 95% CI: `100.00%, 100.00%`; exact binomial 95% CI: `97.59%, 100.00%`) while dismissing `120/6,184` examinations (`1.94%`; specificity, `1.99%` [`120/6,033`]), whereas `dinov2_rsna` retained `148/151` (`98.01%`; 95% CI: `95.45%, 100.00%`) and dismissed `598/6,184` (`9.67%`; specificity, `9.86%` [`595/6,033`]).

Conversely, `gmic_pretrained` achieved the highest primary AUROC (`0.8541`; 95% CI: `0.8187, 0.8874`) and AUPRC (`0.3437`; 95% CI: `0.2660, 0.4240`) and dismissed `1,501/6,184` examinations (`24.27%`; specificity, `24.81%`), but missed `4/151` cancers (`97.35%` sensitivity). `resnet50_rsna` also achieved `97.35%` sensitivity (`147/151`; `4` missed) with `5.35%` dismissal (`331/6,184`). `ce_b5` and `trust_b5` dismissed `30.48%` (`1,885/6,184`) and `39.57%` (`2,447/6,184`) of examinations, respectively, but sensitivity fell to `90.07%` (`136/151`; `15` missed) and `84.77%` (`128/151`; `23` missed). Figure 3 separates correctly dismissed noncancer studies from missed cancers. Two-stage nested bootstrap propagating source-threshold estimation uncertainty substantially widened sensitivity intervals (e.g., `gmic_pretrained`: `89.37%–99.37%`; `ce_b5`: `73.51%–98.73%`; `nyu_fourview_pretrained`: `96.18%–100.00%`) (Supplementary Table S2). Results held in full-cohort (`N = 6,359`) and cluster-collapsed (`N = 5,868`, `149` positive clusters) analyses (Supplementary Table S3).

### Source-to-Target Differences and Score Shifts

Comparing RSNA out-of-fold estimates with NLBS results revealed divergent threshold transfer (Figures 4 and 5). `ce_b5` and `trust_b5` exhibited pronounced downward score shifts on NLBS (median score shifts among cancer-positive examinations of `-0.2365` and `-0.1991`; Kolmogorov-Smirnov `D = 0.5538` and `0.5649`, both `P < 10^-16`), explaining why cancers fell below frozen thresholds (Supplementary Figure S6). In contrast, `nyu_fourview_pretrained` showed near-zero shift among cancer-positive examinations (`-0.0040`; `D = 0.0662`, `P = 0.94`), and `gmic_pretrained` showed an upward median shift among cancer-positive examinations (`+0.1440`).

### Training-Regime, Cross-Model, and Pretrained Strategy Analyses

#### Within-architecture training-regime comparisons

In Experiment 1 (Table 4, Supplementary Figure S2), RSNA fine-tuning of GMIC slightly raised NLBS AUROC (`0.8541` to `0.8624`; 95% CI: `0.8273, 0.8954`) and overall dismissal (`24.27%` to `33.15%` [`2,050/6,184`]), but reduced sensitivity from `97.35%` (`4` missed) to `96.03%` (`145/151`; `6` missed). Head-only fine-tuning of NYU Four-View slightly lowered AUROC (`0.7925` to `0.7846`) and raised dismissal (`1.94%` to `14.68%` [`908/6,184`]), while reducing sensitivity from `100.00%` (`0` missed) to `96.69%` (`146/151`; `5` missed).

#### Cross-model paired contrasts and missed-cancer overlap

On NLBS (`N = 6,184`), `ce_b5` exceeded `trust_b5` on the shared Mammo-CLIP backbone by `+0.0048` AUROC (95% CI: `+0.0005, +0.0090`) and `+5.28` percentage points sensitivity (`90.07%` vs `84.77%`; unadjusted McNemar `P = 0.0078`, `8` vs `0` cancers retained; Holm-adjusted across 15 pairs, `P = 0.074`), while dismissing `9.10` percentage points fewer studies (Table 4). `gmic_pretrained` exceeded `ce_b5` by `+0.1452` AUROC (`P = 0.0074`, Holm `P = 0.074`) and `nyu_fourview_pretrained` by `+0.0613` AUROC (sensitivity difference `-2.63` percentage points, `P = 0.125`, Holm `P = 0.75`). Contrasts between `trust_b5` and `dinov2_rsna`, `resnet50_rsna`, `gmic_pretrained`, and `nyu_fourview_pretrained` remained significant after Holm correction (`P <= 0.0017`) (Supplementary Table S7).

Of `151` NLBS cancers, `121` (`80.13%`) were detected by all six primary models and `30` (`19.87%`) were missed by at least one (Table 4, Supplementary Figure S5). `ce_b5` and `trust_b5` shared substantial errors (Jaccard `0.652` at 98% and `0.903` at 95%), whereas `dinov2_rsna`'s `3` misses were disjoint from all other models (Jaccard `0.000`).

#### Threshold-independent pretrained comparisons

In Experiment 2 (Category C on NLBS, `N = 6,184`), NYU-pretrained architectures outperformed the CBIS-DDSM film convolutional neural network (CNN) (`end2end_cbis_ddsm` AUROC, `0.5292` [95% CI: `0.4796, 0.5783`]): `gmic_pretrained` (`0.8541`; `gmic - end2end` ΔAUROC `+0.3249`, 95% CI: `+0.2653, +0.3823`), `glam_pretrained` (`0.8006`; `glam - end2end` ΔAUROC `+0.2714`, 95% CI: `+0.2146, +0.3291`), and `nyu_fourview_pretrained` (`0.7925`; `nyu - end2end` ΔAUROC `+0.2633`, 95% CI: `+0.2077, +0.3200`) (Table 4, Supplementary Table S4, Supplementary Figure S4).

### Secondary External Stress Tests and Failure Mechanisms

Across four non-screening cohorts, models exhibited distinct failure patterns (Figure 6, Supplementary Tables S5–S6). First, **downward score shift** occurred on CMMD (`N = 826` four-view; `765` cancers), where `ce_b5` and `trust_b5` dropped to `48.76%` (`373/765`; `392` missed) and `45.36%` (`347/765`; `418` missed) sensitivity despite moderate AUROC (`0.6414` and `0.6474`); `gmic_rsna_finetuned` achieved `0.7059` AUROC (`96.86%` sensitivity) on CMMD and `0.7426` AUROC (`93.58%` sensitivity) on LUMINA (`N = 468`).

Second, **clinical-spectrum collapse with upward score shift** occurred on IMDB (`1,665` four-view FFDM studies, predominantly prior-cancer follow-up). All six models dropped to near-chance discrimination in pathology-confirmed Analysis A (`N = 284`; AUROC, `0.5035–0.5515`; `r2` `N = 223`, `0.5040–0.5632`) and exploratory Analysis B (`N = 1,663`; AUROC, `0.5102–0.5444`), flagging nearly all examinations (`nyu_fourview_rsna_finetuned`: `99.60%` sensitivity, `0.85%` apparent specificity).

Third, **legacy-film domain collapse** occurred on MIAS (`161` digitized film pairs; `52` cancers). All five eligible models dropped to near-chance AUROC (`0.4486–0.5567`), with `dinov2_rsna` and `gmic_rsna_finetuned` inverting below frozen thresholds (`7.69%` [`4/52`] and `15.38%` [`8/52`] sensitivity).

---

## Discussion

In this retrospective multi-cohort evaluation, mammography AI models calibrated to high sensitivity on a single source dataset failed to preserve a uniform sensitivity-dismissal balance when applied unchanged to an unseen Canadian screening cohort. Across six primary configurations on NLBS, models separated along a steep trade-off: models preserving near-target sensitivity (`nyu_fourview_pretrained` at `100.00%` and `dinov2_rsna` at `98.01%`) dismissed fewer than one in ten examinations (`1.94%` and `9.67%`), whereas models dismissing `24%–40%` of examinations (`gmic_pretrained`, `ce_b5`, `trust_b5`) missed between `4` and `23` of `151` cancers.

Clinically, these findings show why AUROC and overall dismissal rate cannot be interpreted without sensitivity at a fixed operating point. A `39.57%` overall dismissal rate for `trust_b5` would appear attractive for simulated workload reduction, yet missing `23` of `151` cancers (`84.77%` sensitivity) is incompatible with screening triage. Conversely, `gmic_pretrained` achieved strong discrimination (`0.8541` AUROC) yet still missed four cancers at its frozen RSNA threshold. Specificity measures correctly dismissed noncancer examinations (`TN/[TN+FP]`), whereas overall dismissal (`[TN+FN]/N`) also counts missed cancers; conflating them obscures triage risk.

Our training-regime and cross-model analyses clarify how model design shapes these trade-offs. Fine-tuning pretrained NYU specialists on RSNA increased NLBS dismissal, but reduced sensitivity in both GMIC (`97.35%` to `96.03%`) and NYU Four-View (`100.00%` to `96.69%`). Source fine-tuning thus altered operating-point calibration without guaranteeing safer external rule-out. On the shared Mammo-CLIP backbone, adding focal and dynamic dismissal losses (`trust_b5`) lowered sensitivity compared with binary cross-entropy (`ce_b5`), which retained eight more cancers (`P = 0.0078`, nominal; `P = 0.074` Holm-adjusted across 15 pairs). Meanwhile, missed-cancer overlap analysis showed that `ce_b5` and `trust_b5` failed largely on the same cases, whereas `dinov2_rsna` and `gmic_pretrained` missed disjoint cancers—indicating architecture-dependent errors, though whether ensembling improves safety remains untested.

Secondary stress tests across four additional countries demonstrated that failure mechanisms vary by clinical context. On biopsy-enriched CMMD, downward score shifts caused `ce_b5` and `trust_b5` to miss roughly half of all cancers at frozen thresholds. On Indian tertiary-oncology FFDM studies (IMDB), dominated by prior-cancer follow-up, all models lost discrimination and flagged nearly all post-treatment breasts. On legacy digitized film (MIAS), FFDM-trained models collapsed to near-chance ranking and inverted below source thresholds.

Our findings extend recent external validation and triage literature. Schurz et al. (6) demonstrated calibration-population mismatch, and Lotter et al. (7) showed acquisition parameters alter AI sensitivity and specificity. Graham-Knight et al. (5) externally tested a commercial algorithm in Canadian screening, while Rothwell et al. (8) evaluated eight commercial systems for low-suspicion triage in the United Kingdom. Unlike studies using target-site recalibration (12), proprietary thresholds (8), or discrimination-only benchmarks (9,10), our study isolates source-only `98%`-sensitivity thresholds transferred zero-label to an external screening cohort, paired with within-architecture fine-tuning, missed-cancer overlap, and multi-country stress tests—informing recent automation risk-benefit frameworks (33).

Several limitations apply. First, NLBS is our sole external population-screening cohort; CMMD, LUMINA, IMDB, and MIAS are diagnostic, tertiary-oncology, or legacy-film stress tests. Second, the study is retrospective, and expanded experiments were post-hoc extensions after inspecting earlier NLBS results, though target labels remained strictly quarantined via SHA-256 pre-join locks. Third, RSNA-supervised models used one training seed, `trust_b5` is an independent implementation without target recalibration (12), and `nyu_fourview_pretrained` used a single public checkpoint rather than the 100-model ensemble (26). Fourth, multi-seed repeats, component-by-component TRUST ablations, multi-architecture loss ablations, and leave-one-site-out RSNA splits were not performed. Fifth, conditional target CIs omit finite-sample threshold variance from RSNA (`97` cancers), and while our two-stage nested bootstrap quantifies this added variance, `151` positive NLBS examinations (`149` clusters) preclude universal safety claims. Finally, IMDB lacked follow-up for `97.7%` of noncancer labels and had `582` numeric-suffix overlaps across `r1` and `r2` (preventing verification of cross-release individual independence), MIAS lacked craniocaudal views, and no prospective reader study or actual workload reduction was measured.

In conclusion, high discrimination alone does not establish that a mammography AI model can reliably dismiss noncancer examinations in an unseen screening setting. Both cancer sensitivity and correct noncancer dismissal must be evaluated using externally tested, clinically meaningful operating points before considering triage deployment.

---

## Acknowledgments

*[Anonymized for peer review. Author confirmation required for nonauthor contributors, grant/compute support, and mandatory RSNA disclosure of AI-assisted writing and editing tools (tool name, version, creator, and access dates).]*

---

## References

1. Bray F, Laversanne M, Sung H, et al. Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. *CA Cancer J Clin*. 2024;74(3):229–263. doi:10.3322/caac.21834
2. Dembrower K, Wåhlin E, Liu Y, et al. Effect of artificial intelligence-based triaging of breast cancer screening mammograms on cancer detection and radiologist workload: a retrospective simulation study. *Lancet Digit Health*. 2020;2(9):e468–e474. doi:10.1016/S2589-7500(20)30185-0
3. Gommers J, Hernström V, Josefsson V, et al. Interval cancer, sensitivity, and specificity comparing AI-supported mammography screening with standard double reading without AI in the MASAI study: a randomised, controlled, non-inferiority, single-blinded, population-based, screening-accuracy trial. *Lancet*. 2026;407(10527):505–514. doi:10.1016/S0140-6736(25)02464-X
4. Tourasse C, Mesurolle B, Ottavy M, Soler-Michel P, Taourel P. AI as a safety net reader for mammograms classified as normal or benign in the French screening program. *Radiol Artif Intell*. 2026;8(4):e250989. doi:10.1148/ryai.250989
5. Graham-Knight JB, Liang P, Lin W, et al. External testing of a commercial AI algorithm for breast cancer detection at screening mammography. *Radiol Artif Intell*. 2025;7(3):e240287. doi:10.1148/ryai.240287
6. Schurz H, Solander K, Åström D, et al. Simulating mismatch between calibration and target population in AI for mammography: the retrospective VAIB study. *NPJ Digit Med*. 2025;8:259. doi:10.1038/s41746-025-01623-0
7. Lotter W, Hippe DS, Oshiro T, et al. Influence of mammography acquisition parameters on AI and radiologist interpretive performance. *Radiol Artif Intell*. 2025;7(6):e240861. doi:10.1148/ryai.240861
8. Rothwell J, Hickman SE, Payne NR, Kaggie JD, Kilburn-Toppin F, Gilbert FJ. Independent evaluation of eight deep learning breast cancer detection algorithms as a second reader and for triage in a UK breast screening cohort. *Eur Radiol*. 2026. doi:10.1007/s00330-026-12997-4
9. Chłędowski J, Stadnick B, Witowski J, et al. Meta-repository of screening mammography classifiers. *Stud Health Technol Inform*. 2025;329:1884–1885. doi:10.3233/SHTI251263
10. Gabbualoy S, Phasukkit P, Tungjitkusolmun S. Cross-sensor and cross-population generalization of deep learning models for digital mammography: a controlled four-country benchmark of five backbone architectures with statistical significance testing. *Sensors*. 2026;26(12):3911. doi:10.3390/s26123911
11. Roschewitz M, Khara G, Yearsley J, et al. Automatic correction of performance drift under acquisition shift in medical image classification. *Nat Commun*. 2023;14:6608. doi:10.1038/s41467-023-42396-y
12. Hajishafiezahramini P, Hamilton M, Kendall E, Doyle G, Meruvia-Pastor O. TRUST: threshold-recalibrated uncertainty-safe training for certified dismissal in breast cancer screening. *arXiv* preprint arXiv:2609.00300. 2026.
13. Trivedi HM, Vazirabad M, Kitamura FC, Chen Y, Frazer H. Open-source dataset for the RSNA Screening Mammography Cancer Detection Challenge. *Radiol Artif Intell*. 2026;8(2):e250375. doi:10.1148/ryai.250375
14. Radiological Society of North America. RSNA Screening Mammography Breast Cancer Detection (RSNA-SMBC) Dataset. 2024. doi:10.1148/dataset.smbc.2024
15. Kendall E, Hajishafiezahramini P, Hamilton M, Doyle G, Wadden N, Meruvia-Pastor O. Full field digital mammography dataset from a population screening program. *Sci Data*. 2025;12:1479. doi:10.1038/s41597-025-05866-0
16. Cai H, Wang J, Dan T, et al. An online mammography database with biopsy confirmed types. *Sci Data*. 2023;10(1):123. doi:10.1038/s41597-023-02025-1
17. Cui C, Li L, Cai H, et al. The Chinese Mammography Database (CMMD): an online mammography database with biopsy confirmed types for machine diagnosis of breast. The Cancer Imaging Archive; 2021. doi:10.7937/tcia.eqde-4b16
18. Pan H, Durak G, Aktas HE, et al. LUMINA: a multi-vendor mammography benchmark with energy harmonization protocol. *Proc IEEE/CVF Conf Comput Vis Pattern Recognit (CVPR)*. 2026.
19. Nagpal OS, Holla V, Chaturvedi K, et al. The Indian Mammography DataBase (IMDB): a versioned open mammography resource from a screening-naive Indian population for artificial intelligence research. *Mach Learn Biomed Imaging (MELBA)*. 2026. doi:10.59275/j.melba.2026-bd61
20. Suckling J, Parker J, Dance DR, et al. The Mammographic Image Analysis Society digital mammogram database. *Excerpta Medica Int Congr Ser*. 1994;1069:375–378.
21. Suckling J, Parker J, Dance DR, et al. The Mammographic Image Analysis Society (MIAS) Database of Digital Mammograms (Version 1.21). Apollo - University of Cambridge Repository. doi:10.17863/CAM.105113
22. Ghosh S, Poynton CB, Visweswaran S, Batmanghelich K. Mammo-CLIP: a vision language foundation model to enhance data efficiency and robustness in mammography. *Lect Notes Comput Sci*. 2024;15012:632–642. doi:10.1007/978-3-031-72390-2_59
23. Oquab M, Darcet T, Moutakanni T, et al. DINOv2: learning robust visual features without supervision. *Trans Mach Learn Res*. 2024. https://arxiv.org/abs/2304.07193
24. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *Proc IEEE Conf Comput Vis Pattern Recognit (CVPR)*. 2016:770–778. doi:10.1109/CVPR.2016.90
25. Shen Y, Wu N, Phang J, et al. An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization. *Med Image Anal*. 2021;68:101908. doi:10.1016/j.media.2020.101908
26. Wu N, Phang J, Park J, et al. Deep neural networks improve radiologists' performance in breast cancer screening. *IEEE Trans Med Imaging*. 2020;39(4):1184–1194. doi:10.1109/TMI.2019.2945514
27. Liu K, Shen Y, Wu N, et al. Weakly-supervised high-resolution segmentation of mammography images for breast cancer diagnosis. *Proc Mach Learn Res*. 2021;143:451–472.
28. Shen L, Margolies LR, Rothstein JH, Fluder E, McBride R, Sieh W. Deep learning to improve breast cancer detection on screening mammography. *Sci Rep*. 2019;9:12495. doi:10.1038/s41598-019-48995-4
29. Clopper CJ, Pearson ES. The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*. 1934;26(4):404–413. doi:10.1093/biomet/26.4.404
30. Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. *Radiol Artif Intell*. 2024;6(4):e240300. doi:10.1148/ryai.240300
31. Sounderajah V, Guni A, Liu X, et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nat Med*. 2025;31(10):3283–3289. doi:10.1038/s41591-025-03953-8
32. von Elm E, Altman DG, Egger M, Pocock SJ, Gøtzsche PC, Vandenbroucke JP. The Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) statement: guidelines for reporting observational studies. *PLoS Med*. 2007;4(10):e296. doi:10.1371/journal.pmed.0040296
33. Bernstein MH, Chung M, Yala A, Baird GL. A novel statistical framework for quantifying risks and benefits of AI automation in screening mammography. *PLoS Digit Health*. 2026;5(2):e0001231. doi:10.1371/journal.pdig.0001231

---

## Figure Legends

**Figure 1.** Study design and NL-Breast-Screening (NLBS) cohort construction. **(A)** Mammography artificial intelligence (AI) configurations were trained or obtained as specified, and model-specific thresholds targeting 98% and 95% sensitivity were selected using Radiological Society of North America (RSNA) source labels only. Predictions were locked before NLBS outcome joining; target cancer labels were not used for model training, checkpoint selection, or threshold calibration. **(B)** NLBS record linkage distinguishes Digital Imaging and Communications in Medicine (DICOM) images, `StudyInstanceUID` examinations, connected patient-like clusters, and matched four-view examination units. The primary cohort comprised 6,184 examination units (26,157 images) from 5,868 clusters, including 151 cancer-positive examinations (149 positive clusters).

**Figure 2.** Cancer sensitivity versus correct noncancer dismissal on the NLBS four-view cohort (`N = 6,184`; 151 cancers) at frozen RSNA 98% sensitivity thresholds. Each point represents one model configuration. The horizontal dashed line marks 98% observed target sensitivity. The x-axis shows specificity (`TN / 6,033`), representing the proportion of noncancer examinations correctly dismissed, rather than overall dismissal rate. Bubble size represents area under the receiver operating characteristic curve (AUROC).

**Figure 3.** Composition of examinations falling below each model's frozen RSNA 98% threshold on NLBS (`N = 6,184`). Bars separate noncancer examinations correctly dismissed (true negatives [TN]) from cancer-positive examinations incorrectly dismissed (false negatives [FN]). Total bar length represents the overall number of examinations dismissed.

**Figure 4.** Source-to-target comparison of model sensitivity and discrimination. RSNA two-fold out-of-fold (OOF) source estimates (`N = 2,382`; 97 cancers) are compared descriptively with NLBS external results (`N = 6,184`; 151 cancers). Source thresholds were selected on full RSNA `val_calib` and frozen before NLBS outcome evaluation.

**Figure 5.** Area under the receiver operating characteristic curve (AUROC) for the six primary model configurations on NLBS (`N = 6,184`), with 2,000-replicate cluster bootstrap 95% confidence intervals (CIs). The dashed vertical line indicates chance-level discrimination (0.50).

**Figure 6.** External-cohort discrimination and sensitivity at frozen RSNA 98% thresholds. **(A)** AUROC. **(B)** Cancer sensitivity. Panels show the six RSNA-supervised or RSNA-fine-tuned configurations (`CE-only`, `TRUST-style`, `DINOv2 RSNA`, `ResNet-50 RSNA`, `GMIC RSNA-ft`, and `NYU RSNA-ft`) rather than the original pretrained GMIC and NYU checkpoints evaluated in Figures 2–5. NLBS (`N = 6,184`) is the only external population-screening cohort; CMMD (`N = 826` four-view) and LUMINA (`N = 468`) are diagnostic cohorts, IMDB (`N = 223` strict `r2` pathology-confirmed shown in panel; `N = 1,663` exploratory) is a tertiary-oncology/diagnostic cohort with limited negative follow-up, and MIAS (`N = 161` bilateral mediolateral oblique pairs) is a legacy digitized-film stress test. Unavailable model-cohort combinations (NYU Four-View on LUMINA and MIAS) are marked `N/A`. Cohorts are not pooled.

---

## Tables

### Table 1. Dataset and Cohort Characteristics

| Dataset | Country | Clinical Role | Images | Examinations / Pairs | Cancer-Positive | Non-Cancer | Patient-Like Clusters / Linkage | Study Status | Screening Dismissal Claims Permitted? |
|---|---|---|---:|---:|---:|---:|---|---|---|
| **RSNA** | USA / Australia | Organized screening (source) | 54,706 | 11,913 (`val_calib`: 2,382) | 486 (`val_calib`: 97) | 11,427 (`val_calib`: 2,285) | 11,913 patients | Source training & calibration | No (source only) |
| **NLBS (Full)** | Canada | Provincial screening | 26,988 | 6,359 | 151 | 6,208 | 5,942 clusters (149 pos) | Secondary sensitivity | Yes (view-agnostic only) |
| **NLBS (4-View)** | Canada | Provincial screening | 26,157 | 6,184 | 151 | 6,033 | 5,868 clusters (149 pos) | **Primary external** | **Yes (ONLY primary screening cohort)** |
| **CMMD (Full / 4-View)** | China | Biopsy-enriched diagnostic | 5,202 | 1,775 / 826 | 1,310 / 765 | 465 / 61 | 1,775 / 826 cases | Secondary stress test | No |
| **LUMINA** | Turkey | Multi-vendor diagnostic | 1,285 | 468 | 218 | 250 | 468 cases | Secondary stress test | No |
| **IMDB (4-View FFDM)** | India | Tertiary oncology / diagnostic | 6,660 | 1,665 (`r1`: 304; `r2`: 1,361; A: 284; B: 1,663)* | 252 (+1 ambig) | 1,411 (32 path; 1,379 no FU; +1 ambig) | Independence unverified across `r1`/`r2` (0 `StudyUID` overlap; 582 numeric-suffix overlaps) | Secondary stress test | No |
| **MIAS (v1.21)** | UK | Legacy digitized screen-film | 322 | 161 MLO pairs | 52 | 109 (56 benign, 53 normal) | 161 pairs | Secondary stress test | No |

*Note.—*NLBS = NL-Breast-Screening; RSNA = Radiological Society of North America; CMMD = Chinese Mammography Database; IMDB = Indian Mammography DataBase; MIAS = Mammographic Image Analysis Society; FFDM = full-field digital mammography; FU = follow-up; MLO = mediolateral oblique. RSNA age: mean 58.6 ± 9.9 years (range, 26–89; 11,905 recorded). NLBS 4-view age: mean 59.8 ± 7.0 years (range, 45–83; 6,030 recorded). \*IMDB Analysis A (`N = 284`: `61` `r1` + `223` `r2`) includes pathology-confirmed cases only; Analysis B (`N = 1,663`: `304` `r1` + `1,359` `r2`) excludes two ambiguous cases.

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

| Model | AUROC (95% CI) | AUPRC (95% CI) | TP / FN / TN / FP | Sensitivity, % (95% CI)* | Specificity, % (95% CI) | Overall Dismissal, % (95% CI) | Missed Cancers | CP99 UB, % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ce_b5` | 0.7089 (0.6668, 0.7463) | 0.0548 (0.0418, 0.0764) | 136 / 15 / 1,870 / 4,163 | 90.07 (85.00, 94.33) | 31.00 (29.75, 32.17) | 30.48 (29.26, 31.65) | 15 | 1.41 |
| `trust_b5` | 0.7040 (0.6617, 0.7423) | 0.0539 (0.0409, 0.0747) | 128 / 23 / 2,424 / 3,609 | 84.77 (78.72, 90.23) | 40.18 (38.91, 41.48) | 39.57 (38.31, 40.83) | 23 | 1.50 |
| `dinov2_rsna` | 0.6299 (0.5861, 0.6710) | 0.0425 (0.0320, 0.0628) | 148 / 3 / 595 / 5,438 | 98.01 (95.45, 100.00) | 9.86 (9.09, 10.61) | 9.67 (8.91, 10.40) | 3 | 1.67 |
| `resnet50_rsna` | 0.6452 (0.5935, 0.6941) | 0.1039 (0.0656, 0.1597) | 147 / 4 / 327 / 5,706 | 97.35 (94.48, 99.38) | 5.42 (4.83, 6.01) | 5.35 (4.77, 5.95) | 4 | 3.47 |
| `gmic_pretrained` | 0.8541 (0.8187, 0.8874) | 0.3437 (0.2660, 0.4240) | 147 / 4 / 1,497 / 4,536 | 97.35 (94.44, 99.39) | 24.81 (23.65, 25.93) | 24.27 (23.13, 25.38) | 4 | 0.77 |
| `nyu_fourview_pretrained` | 0.7925 (0.7551, 0.8280) | 0.1490 (0.1066, 0.2118) | 151 / 0 / 120 / 5,913 | 100.00 (100.00, 100.00)* | 1.99 (1.64, 2.37) | 1.94 (1.59, 2.31) | 0 | 3.76 |

*Note.—*CIs are 2,000-replicate cluster bootstrap intervals over `split_cluster_id` (`5,868` clusters), conditional on frozen RSNA `val_calib` thresholds. Specificity = `TN / 6,033`; Overall Dismissal = `(TN + FN) / 6,184`. CP99 UB = one-sided 99% Clopper-Pearson upper bound on cancer prevalence among dismissed examinations. \*Exact Clopper-Pearson 95% binomial CIs for sensitivity: `ce_b5` (84.15, 94.33), `trust_b5` (78.03, 90.09), `dinov2_rsna` (94.30, 99.59), `resnet50_rsna` (93.36, 99.27), `gmic_pretrained` (93.36, 99.27), and `nyu_fourview_pretrained` (97.59, 100.00).

### Table 4. Core Training-Regime, Paired Cross-Model, Pretrained Strategy, and Overlap Analyses on NLBS (`N = 6,184`)

| Panel & Comparison | AUROC (95% CI) or ΔAUROC | AUPRC | Sensitivity, % (Missed) or ΔSens | Specificity, % | Overall Dismissal, % | Key Finding / P Value |
|---|---|---|---|---|---|---|
| **Panel A: Within-Architecture RSNA Fine-Tuning (Exp 1)** | | | | | | |
| `gmic_pretrained` vs `gmic_rsna_finetuned` | 0.8541 vs 0.8624 | 0.3437 vs 0.3345 | 97.35% (4) vs 96.03% (6) | 24.81 vs 33.88 | 24.27 vs 33.15 | +8.88 pp dismissal, +2 missed cancers |
| `nyu_fourview_pretrained` vs `nyu_fourview_rsna_finetuned` | 0.7925 vs 0.7846 | 0.1490 vs 0.1599 | 100.00% (0) vs 96.69% (5) | 1.99 vs 14.97 | 1.94 vs 14.68 | +12.74 pp dismissal, +5 missed cancers |
| **Panel B: Paired Cross-Model Contrasts (Frozen 98%)** | | | | | | |
| `ce_b5` minus `trust_b5` (same backbone) | +0.0048 (+0.0005, +0.0090) | — | +5.28 pp (+1.90, +9.15) | — | -9.10 pp | McNemar `P = 0.0078` (Holm `P = 0.074`; 8 vs 0 retained) |
| `ce_b5` minus `gmic_pretrained` | -0.1452 (-0.1866, -0.1014) | — | -7.25 pp (-12.27, -2.61) | — | +6.20 pp | McNemar `P = 0.0074` (Holm `P = 0.074`) |
| `gmic_pretrained` minus `nyu_fourview_pretrained` | +0.0613 (+0.0264, +0.0971) | — | -2.63 pp (-5.56, -0.61) | — | +22.32 pp | McNemar `P = 0.125` (Holm `P = 0.75`) |
| **Panel C: Threshold-Independent Pretrained (Exp 2, Cat C)** | | | | | | |
| `gmic_pretrained` vs `glam_pretrained` | 0.8541 vs 0.8006 | 0.3437 vs 0.1163 | N/A | N/A | N/A | `gmic - glam` ΔAUROC = +0.0535 (+0.0257, +0.0801) |
| `gmic_pretrained` vs `end2end_cbis_ddsm` | 0.8541 vs 0.5292 | 0.3437 vs 0.0446 | N/A | N/A | N/A | `gmic - end2end` ΔAUROC = +0.3249 (+0.2653, +0.3823) |
| `glam_pretrained` vs `end2end_cbis_ddsm` | 0.8006 vs 0.5292 | 0.1163 vs 0.0446 | N/A | N/A | N/A | `glam - end2end` ΔAUROC = +0.2714 (+0.2146, +0.3291) |
| `nyu_fourview_pretrained` vs `end2end_cbis_ddsm` | 0.7925 vs 0.5292 | 0.1490 vs 0.0446 | N/A | N/A | N/A | `nyu - end2end` ΔAUROC = +0.2633 (+0.2077, +0.3200) |
| **Panel D: Missed-Cancer Overlap Summary (Frozen 98%, 151 Cancers)** | | | | | | |
| All 6 primary models | — | — | 121/151 retained by all; 30/151 missed by >=1 | — | — | `ce_b5`/`trust_b5` Jaccard = 0.652; `dinov2_rsna` 3 misses disjoint (Jaccard = 0.000) |

*Note.—*Exp = Experiment; Cat C = Category C (no RSNA calibration or arbitrary 0.5 cutoff applied); N/A = not applicable; pp = percentage points. Panel A and Panel C ΔAUROC values report point differences (bootstrap means in Panel C: `+0.0529`, `+0.3245`, `+0.2716`, `+0.2632`); Panel B reports 2,000-replicate cluster bootstrap means (`+0.0613` for `gmic - nyu` vs `+0.0617` point difference; `+5.28 pp` for `ce - trust` vs `+5.30 pp` point difference).
