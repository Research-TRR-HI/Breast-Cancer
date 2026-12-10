# Paper 1 — Full Manuscript Draft (v2.2)

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Governing Research Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Anonymized Abbreviated Title Page

**Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort

**Short Running Title:** Source-Calibrated Mammography AI External Triage

**Article Type:** Original Research

**Summary Statement:** **Across 6,184 Canadian screening mammograms, no source-calibrated artificial intelligence model paired 98% sensitivity with high noncancer dismissal, while diagnostic, oncology, and digitized-film stress tests showed context-dependent failures.**

**Key Points:**
- Across 6,184 four-view NL-Breast-Screening examinations (151 cancers; 5,868 patient-like clusters), only two of six source-calibrated models achieved at least 98% observed sensitivity (NYU Four-View: 100.00%, 1.94% dismissal; DINOv2 RSNA: 98.01%, 9.67% dismissal), whereas models dismissing 24%–40% missed 4–23 cancers.
- High discrimination did not ensure threshold transportability: pretrained GMIC achieved an area under the receiver operating characteristic curve (AUROC) of 0.8541 yet missed four cancers (97.35% sensitivity) at its frozen source threshold, and source fine-tuning increased dismissal at the cost of additional missed cancers.
- Unpooled external stress tests showed distinct failure mechanisms: downward score shifts on diagnostic CMMD, variable ranking on LUMINA, near-chance discrimination with upward score shifts on tertiary-oncology IMDB, and score collapse on legacy digitized MIAS film.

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

**Purpose:** To evaluate whether source-calibrated mammography artificial intelligence (AI) models preserve high cancer sensitivity while dismissing noncancer examinations in unseen screening and secondary cohorts.

**Materials and Methods:** This retrospective study evaluated six primary configurations—four Radiological Society of North America (RSNA)–trained (2013–2020 United States, 2013–2015 Australia; 2,382 patients; 97 cancers) and two pretrained models—plus four expanded models. Thresholds targeting 98% sensitivity were selected on RSNA and frozen before outcome joining. Primary testing used Canadian NL-Breast-Screening (NLBS; published 2025, dates redacted) four-view studies (6,184 studies; 5,868 clusters; 151 cancers). Secondary cohorts comprised Chinese (2012–2016; 826), Turkish (2026; 468), Indian (2026; 1,663), and United Kingdom digitized-film (1994; 161) archives, unpooled. Uncertainty used cluster bootstrap, exact binomial, cluster randomization, and cluster Z tests.

**Results:** At frozen 98% thresholds on NLBS, DINOv2 RSNA achieved 98.01% sensitivity (148/151; 9.67% dismissal; area under the receiver operating characteristic curve [AUROC], 0.6299) and New York University (NYU) Four-View achieved 100.00% (151/151; 149/149 clusters; 1.94% dismissal; AUROC, 0.7925). Pretrained Globally-Aware Multiple Instance Classifier (GMIC) achieved highest AUROC (0.8541 [95% confidence interval: 0.8187, 0.8874]) with 97.35% sensitivity (147/151; 24.27% dismissal). Cross-entropy and dynamic-dismissal EfficientNet-B5 dismissed 30.48% and 39.57% yet dropped to 90.07% and 84.77% sensitivity. Fine-tuning GMIC and NYU increased dismissal (33.15%, 14.68%) but lowered sensitivity (96.03%, 96.69%). Secondary cohorts showed downward shifts (Chinese, 45.36%–48.76% sensitivity), near-chance Indian AUROC (0.5035–0.5515), and film collapse (7.69%–15.38%).

**Conclusion:** High discrimination alone does not ensure that frozen mammography AI thresholds preserve sensitivity and noncancer dismissal across hospitals.

---

## Introduction

Population mammography screening reduces breast cancer mortality, yet radiologists must interpret large volumes of normal examinations to detect a small fraction of cancers (1). Artificial intelligence (AI) systems have therefore been proposed to triage low-suspicion studies and potentially dismiss noncancer examinations from manual review (2). Recent randomized and retrospective studies show that AI-supported screening can reduce reading workload without sacrificing cancer detection when embedded within controlled clinical workflows (3–5).

However, reliable triage requires two distinct capabilities. First, a model must rank cancer-positive examinations above noncancer examinations. Second, when a fixed decision threshold selected at a source hospital is applied unchanged at an unseen hospital, the model must still retain nearly every cancer while correctly dismissing a meaningful proportion of noncancer examinations. Retaining almost all examinations preserves sensitivity with negligible workload reduction, whereas dismissing many examinations at the expense of missed cancers is clinically unacceptable.

Previous multi-center studies show that mammography AI performance shifts across scanners, clinical populations, and calibration cohorts (6–10). Prior benchmarks have focused predominantly on discrimination metrics such as area under the receiver operating characteristic curve (AUROC), evaluated target-recalibrated thresholds, or tested commercial triage systems with proprietary cutoffs (8–10). Unlabeled acquisition-alignment approaches have also been investigated (11), whereas the Threshold-Recalibrated Uncertainty-Safe Training (TRUST) preprint evaluated calibration using 20% labeled target-site data (12). Less is known about how materially different model families—vision-language backbones, self-supervised vision transformers, standard convolutional neural networks (CNNs), and pretrained specialist models—behave when source-calibrated operating thresholds are transferred strictly without target labels to an external screening cohort and diverse clinical stress tests.

We investigated whether existing mammography AI models can reliably dismiss noncancer examinations in unseen hospitals under zero-target-label transfer. Using fixed thresholds calibrated solely on the Radiological Society of North America (RSNA) Screening Mammography dataset (13,14), we evaluated six primary and four expanded configurations on the Canadian NL-Breast-Screening (NLBS) cohort (15) alongside unpooled diagnostic, tertiary-oncology, and digitized-film cohorts from four countries (16–21). We hypothesized that strong source or external discrimination would not automatically preserve high-sensitivity operating points after transfer and that architectures would exhibit distinct error profiles.

---

## Materials and Methods

### Study Design and Datasets

This retrospective study analyzed de-identified public archives; no prospective human-reader comparison was performed, and all eligible examinations were analyzed without a priori power calculation. Source releases reported ethical oversight—including Newfoundland and Labrador Health Research Ethics Board approval (2025.020) with consent waiver for NLBS (15)—while institutional secondary-analysis determination remains pending ([AUTHOR CONFIRMATION REQUIRED]).

RSNA data (54,706 images; 11,913 women from the United States [2013–2020] and Australia [2013–2015]; 1-year biopsy-confirmed screening labels; mean age, 58.6 ± 9.9 years [range, 26–89; 11,905 recorded]) served solely as source data (13,14). NLBS (published 2025; Digital Imaging and Communications in Medicine [DICOM] dates redacted; 26,988 images) was the sole external population-screening cohort, including pathology-confirmed cancers, false-positive recalls, and negative controls (15). Unpooled stress tests comprised biopsy-confirmed Chinese Mammography Database (CMMD; July 2012–January 2016; 5,202 images) (16,17), pathology-confirmed Turkish multi-vendor LUMINA (published 2026, dates unreported; 1,285 evaluated of 1,824 raw images; 468 studies) (18), Indian Mammography DataBase (IMDB; released 2026, r1 2020, dates neutralized; 12,674 images) (19), and UK Mammographic Image Analysis Society (MIAS v1.21; 1994; 322 digitized films; historical labels) (20,21).

### Cohort Construction and Linkage Units

RSNA patients were split into training (8,339; 340 cancers), training-calibration (1,192; 49 cancers), and validation-calibration (val_calib, 2,382; 97 cancers) sets. In NLBS, 26,988 images spanned 5,997 case folders containing 6,430 subdirectories (385 folders held multiple visits). Merging 71 cross-folder duplicate aliases with identical StudyInstanceUID values yielded 6,359 unique examinations (151 cancers) linked into 5,942 Union-Find patient-like clusters (149 positive clusters); redacted PatientID and dates precluded merging unlinked repeats. Excluding 175 incomplete-view studies yielded the primary NLBS four-view cohort: 6,184 studies across 5,868 clusters (151 cancers in 149 clusters; 6,033 noncancer: 4,557 normal, 1,476 false-positive recalls; age 59.8 ± 7.0 years, range 45–83 across 6,030 recorded; sex unrecorded). Those 6,184 studies contained 26,157 associated images for view-agnostic models and 24,736 canonical four-view images (one per view slot) for four-view models.

CMMD (1,775 studies; 1,310 cancers) yielded 826 four-view studies (765 malignant, 61 benign); LUMINA (468; 218 malignant) lacked four-view sets. IMDB (1,665 four-view full-field digital mammography [FFDM] studies) separated into pathology-confirmed Analysis A (284: 252 malignant, 32 benign) and exploratory Analysis B (1,663 excluding two ambiguous cases; 1,379/1,411 noncancer labels lacked adequate follow-up); r1 (304) and r2 (1,361) were analyzed separately plus exploratorily combined because 582 numeric-suffix overlaps (0 StudyInstanceUID overlap) leave independence unverified. MIAS comprised 161 bilateral mediolateral oblique pairs (52 malignant, 56 benign, 53 normal; 0 craniocaudal views).

### Model Configurations, Preprocessing, and Locking

Six primary configurations spanned Stratum A (RSNA-supervised, seed 42) and Stratum B (NYU-pretrained without RSNA training) (Table 2): Mammo-CLIP EfficientNet-B5 with binary cross-entropy (BCE) (ce_b5) (22); independent TRUST-style Mammo-CLIP EfficientNet-B5 with focal and dynamic dismissal losses (trust_b5) (12), evaluated zero-target-label without target recalibration; frozen DINOv2 Vision Transformer (ViT-S/14) with RSNA linear head (dinov2_rsna) (23); ImageNet-initialized ResNet-50 fine-tuned on RSNA (resnet50_rsna) (24); Globally-Aware Multiple Instance Classifier (gmic_pretrained) (25); and single-checkpoint NYU Four-View CNN (nyu_fourview_pretrained) (26). Post-hoc expansions evaluated RSNA-fine-tuned GMIC and NYU Four-View (Experiment 1), Category C threshold-independent discrimination adding Global-Local Activation Maps (GLAM) (27) and End2End Curated Breast Imaging Subset of Digital Database for Screening Mammography (CBIS-DDSM) (28) (Experiment 2), and six RSNA-supervised or fine-tuned models on CMMD, LUMINA, IMDB, and MIAS (Experiment 3).

DICOM decoding used Modality and Value-of-Interest lookup tables with MONOCHROME1 inversion (MIAS rotated upright). Stratum A mirrored right breasts, segmented via border-median thresholding (0 NLBS fallbacks), quantized to uint16, and resized (1520x912 Mammo-CLIP; 518x518 DINOv2; 854x512 ResNet-50). NYU/GMIC aligned chest walls (fliplr) and z-scored inputs (2944x1920 GMIC; 2677x1942/2974x1748 NYU Four-View, 10 test-time augmentations, seed 0), aggregating via study maximum or max(L, R) (Supplement Section S1). Thresholds targeting 98% and 95% sensitivity were calibrated on full RSNA val_calib and SHA-256 locked before target outcome joining; scores below threshold represented proposed dismissals.

### Statistical Analysis

We reported examination-level AUROC, area under the precision-recall curve (AUPRC), sensitivity, specificity, overall dismissal, false omission rate, missed cancers, and one-sided 99% Clopper-Pearson upper bounds (29). Primary 95% confidence intervals (CIs) used 2,000-replicate split_cluster_id bootstrap resampling (seed 42) conditional on frozen thresholds. Exact Clopper-Pearson 95% binomial CIs (assuming independence) and cluster-level cancer retention across all 149 positive clusters (requiring all positive exams in a cluster retained) supplemented sensitivity. A two-stage nested bootstrap (2,000 replicates) propagated RSNA threshold variance without target-label leakage. Paired contrasts across 15 pairs used paired cluster-bootstrap 95% CIs separately for ΔAUROC, Δsensitivity, Δspecificity, and Δdismissal; cancer retention used exact within-cluster sign-flip randomization (149 clusters), and overall dismissal used cluster-adjusted paired Z tests (5,868 clusters; 50,000-replicate cluster permutations), Holm-Bonferroni adjusted per 15-pair family (alpha = 0.05). Median score shifts and Kolmogorov-Smirnov (KS) D statistics were descriptive without P values due to NLBS clustering. Analyses used Python 3.12.10 (SciPy 1.17.1, NumPy 2.5.3, scikit-learn 1.9.0; external review [AUTHOR CONFIRMATION REQUIRED]) per CLAIM 2024, STARD-AI 2025, and STROBE (30–32).

---

## Results

### Cohort Characteristics and Source Calibration

Table 1 and Figure 1B summarize all datasets and linkage units. On RSNA val_calib (2,382 patients; 97 cancers), two-fold out-of-fold AUROC ranged from 0.6302 (dinov2_rsna) to 0.8301 (gmic_pretrained) among primary models and reached 0.8570 for gmic_rsna_finetuned (Supplementary Table S1). Frozen RSNA 98% thresholds were 0.096193 (ce_b5), 0.179548 (trust_b5), 0.183436 (dinov2_rsna), 0.000993 (resnet50_rsna), 0.028874 (gmic_pretrained), 0.021428 (nyu_fourview_pretrained), 0.130208 (gmic_rsna_finetuned), and 0.047732 (nyu_fourview_rsna_finetuned).

### Primary Six-Model NLBS Evaluation

On the primary NLBS four-view cohort (6,184 examinations; 5,868 clusters; 151 cancers; 6,033 noncancer), models diverged sharply between cancer retention and noncancer dismissal (Table 3, Figure 2). Only two configurations met the 98% target: nyu_fourview_pretrained retained all 151/151 cancers (100.00%; conditional cluster 95% CI: 100.00%, 100.00%; exact binomial 95% CI: 97.59%, 100.00%) while dismissing 120/6,184 examinations (1.94%; specificity, 1.99% [120/6,033]), whereas dinov2_rsna retained 148/151 cancers (98.01%; exact binomial 95% CI: 94.30%, 99.59%) while dismissing 598/6,184 (9.67%; specificity, 9.86% [595/6,033]).

Pretrained GMIC achieved the highest primary AUROC (0.8541 [95% CI: 0.8187, 0.8874]) and AUPRC (0.3437 [95% CI: 0.2660, 0.4240]) and dismissed 1,501/6,184 examinations (24.27%; specificity, 24.81% [1,497/6,033]), yet missed 4/151 cancers (97.35% sensitivity). ResNet-50 RSNA likewise retained 147/151 cancers (97.35%) while dismissing 331/6,184 (5.35%; specificity, 5.42% [327/6,033]). Cross-entropy and TRUST-style EfficientNet-B5 achieved larger overall dismissal (30.48% [1,885/6,184] and 39.57% [2,447/6,184]) and specificity (31.00% and 40.18%) at substantial cancer-retention cost: ce_b5 missed 15 cancers (90.07% sensitivity) and trust_b5 missed 23 (84.77% sensitivity) (Figure 3).

Cluster-level sensitivity across the 149 positive clusters matched examination trends identically because all four examinations in the two multi-cancer clusters were retained by every primary model: nyu_fourview_pretrained retained 149/149 positive clusters (100.00%; exact binomial 95% CI: 97.55%, 100.00%), dinov2_rsna retained 146/149 (97.99%), gmic_pretrained and resnet50_rsna retained 145/149 (97.32%), ce_b5 retained 134/149 (89.93%), and trust_b5 retained 126/149 (84.56%). Propagating source-threshold uncertainty via two-stage nested bootstrap substantially widened sensitivity CIs (e.g., nyu_fourview_pretrained: 96.18%–100.00%; gmic_pretrained: 89.37%–99.37%; ce_b5: 73.51%–98.73%; trust_b5: 64.73%–98.73%) (Supplementary Table S2). Patterns persisted in full-cohort (N = 6,359) and cluster-collapsed (N = 5,868) analyses (Supplementary Table S3).

### Source-to-Target Differences and Score Shifts

Descriptively comparing RSNA out-of-fold estimates with NLBS results exposed threshold-transfer divergence (Figures 4 and 5). Among cancer-positive examinations, ce_b5 and trust_b5 shifted sharply downward on NLBS (median score shifts: -0.2365 and -0.1991; descriptive KS D = 0.5538 and 0.5649) (Supplementary Figure S6), pulling cancers below frozen thresholds. Conversely, nyu_fourview_pretrained shifted negligibly among cancer-positive examinations (-0.0040; KS D = 0.0662), while gmic_pretrained shifted upward (+0.1440; KS D = 0.1970).

### Training-Regime, Cross-Model, and Pretrained Strategy Analyses

#### Within-architecture training-regime comparisons

In Experiment 1 (Table 4, Supplementary Figure S2), RSNA fine-tuning of GMIC slightly improved NLBS AUROC (0.8541 to 0.8624 [95% CI: 0.8273, 0.8954]) and increased overall dismissal (24.27% to 33.15% [2,050/6,184]; specificity, 33.88%), but reduced examination sensitivity from 97.35% (4 missed) to 96.03% (145/151; 6 missed; 143/149 clusters [95.97%]). Fine-tuning NYU Four-View slightly lowered AUROC (0.7925 to 0.7846) and raised overall dismissal (1.94% to 14.68% [908/6,184]; specificity, 14.97%), while sensitivity declined from 100.00% (0 missed) to 96.69% (146/151; 5 missed; 144/149 clusters [96.64%]).

#### Cross-model paired contrasts and missed-cancer overlap

Across the 15 NLBS pairs (Table 4, Supplementary Table S7), ce_b5 exceeded trust_b5 on the shared Mammo-CLIP backbone by +0.0049 AUROC (95% CI: +0.0005, +0.0090) and +5.30 percentage points sensitivity (95% CI: +1.90, +9.15; within-cluster randomization nominal P = 0.0078, Holm P = 0.074; 8 vs 0 retained), while dismissing 9.09 percentage points fewer studies (95% CI: -9.79, -8.40; cluster Z = -23.42, Holm P = 2.02 x 10^-120). Pretrained GMIC exceeded ce_b5 by +0.1452 AUROC (95% CI: +0.1014, +0.1866) and +7.28 percentage points sensitivity (within-cluster nominal P = 0.0074, Holm P = 0.074) with 6.21 percentage points lower dismissal (Holm P = 6.14 x 10^-19). Pretrained GMIC exceeded pretrained NYU Four-View by +0.0617 AUROC (95% CI: +0.0264, +0.0971), with -2.65 percentage points sensitivity difference (within-cluster nominal P = 0.125, Holm P = 0.75) and +22.33 percentage points dismissal (cluster Z = 34.43, Holm P = 1.05 x 10^-258). Across all 15 overall-dismissal comparisons, intra-cluster design effects ranged from 1.016 to 1.124 (all cluster-adjusted Z Holm P <= 2.21 x 10^-19; 50,000-replicate permutation P <= 2.0 x 10^-5). Contrasts between trust_b5 and dinov2_rsna, resnet50_rsna, gmic_pretrained, and nyu_fourview_pretrained remained significant for cancer retention after 15-pair Holm adjustment (P <= 0.0017).

Of 151 NLBS cancers, 121 (80.13%) were retained by all six primary models and 30 (19.87%) were missed by at least one (Table 4, Supplementary Figure S5). Misses overlapped substantially between ce_b5 and trust_b5 (Jaccard, 0.652 at 98% and 0.903 at 95%), whereas dinov2_rsna's three misses were disjoint from all other models (Jaccard, 0.000).

#### Threshold-independent pretrained comparisons

In Experiment 2 (Category C on NLBS, N = 6,184), NYU-pretrained models outperformed the CBIS-DDSM digitized-film CNN (end2end_cbis_ddsm AUROC, 0.5292 [95% CI: 0.4796, 0.5783]): gmic_pretrained (0.8541; ΔAUROC, +0.3249 [95% CI: +0.2653, +0.3823]), glam_pretrained (0.8006; ΔAUROC, +0.2714 [+0.2146, +0.3291]), and nyu_fourview_pretrained (0.7925; ΔAUROC, +0.2633 [+0.2077, +0.3200]) (Table 4, Supplementary Table S4, Supplementary Figure S4).

### Secondary External Stress Tests and Failure Mechanisms

Across four non-screening cohorts (Figure 6, Supplementary Tables S5–S6), failure modes diverged by acquisition and clinical context. On diagnostic CMMD (N = 826 four-view; 765 cancers), downward score shifts reduced ce_b5 and trust_b5 sensitivities to 48.76% (373/765) and 45.36% (347/765) despite moderate AUROC (0.6414 and 0.6474), whereas gmic_rsna_finetuned achieved 0.7059 AUROC (96.86% sensitivity) on CMMD and 0.7426 AUROC (93.58% sensitivity) on LUMINA (N = 468). On IMDB (predominantly prior-cancer oncology follow-up), all six models fell to near-chance discrimination in Analysis A (N = 284; AUROC, 0.5035–0.5515) and Analysis B (N = 1,663; AUROC, 0.5102–0.5444), flagging almost every examination (nyu_fourview_rsna_finetuned: 99.60% sensitivity, 0.85% apparent specificity). On digitized-film MIAS (161 pairs; 52 cancers), all five eligible models collapsed to near-chance AUROC (0.4486–0.5567), with dinov2_rsna and gmic_rsna_finetuned dropping to 7.69% (4/52) and 15.38% (8/52) sensitivity.

---

## Discussion

In this retrospective multi-cohort benchmark, mammography AI models calibrated to 98% sensitivity on a single source dataset failed to maintain a balanced combination of cancer retention and noncancer dismissal when transferred unchanged to an unseen Canadian screening cohort. Across six primary configurations on NLBS, models polarized along a steep trade-off: systems maintaining at least 98% sensitivity (nyu_fourview_pretrained at 100.00% and dinov2_rsna at 98.01%) dismissed under 10% of examinations (1.94% and 9.67%), whereas systems dismissing 24%–40% of studies (gmic_pretrained, ce_b5, trust_b5) missed 4 to 23 of 151 cancers.

For clinical triage, these findings highlight why discrimination (AUROC) and overall dismissal rate cannot substitute for operating-point sensitivity and specificity evaluated together. Overall dismissal ([TN+FN]/N) aggregates correctly dismissed noncancer examinations with missed cancers, whereas specificity (TN/[TN+FP]) isolates noncancer dismissal. Although trust_b5 dismissed 39.57% of studies, missing 23 cancers (84.77% sensitivity) is unsuitable for clinical screening triage; conversely, gmic_pretrained achieved high discrimination (0.8541 AUROC) yet still dropped below its frozen threshold on four cancers (97.35% sensitivity).

Cluster-aware statistical inference strengthened interpretation of these cross-model differences. Intra-cluster design effects across repeated NLBS examinations inflated paired dismissal variance by up to 12.4%, underscoring the need for cluster-adjusted testing rather than naive examination-level independence assumptions. Under exact within-cluster randomization across 149 positive clusters, ce_b5 retained eight more cancers than trust_b5 on the same Mammo-CLIP backbone (nominal P = 0.0078, Holm-adjusted P = 0.074), while fine-tuning pretrained GMIC or NYU Four-View on RSNA increased dismissal at the expense of two and five additional missed cancers, respectively. Source fine-tuning therefore modified score distributions rather than guaranteeing safer out-of-distribution rule-out. Disjoint missed-cancer patterns between dinov2_rsna and Mammo-CLIP models suggest complementary failure mechanisms, although prospective or locked multi-model ensemble safety remains untested.

Four secondary datasets clarified how external failures depend on clinical spectrum and acquisition physics. Biopsy-enriched CMMD caused downward score shifts that halved sensitivity for Mammo-CLIP models while preserving moderate ranking in GMIC; post-treatment oncology surveillance in IMDB collapsed discrimination and triggered near-universal flagging; and legacy digitized screen-film in MIAS caused catastrophic score inversion below frozen FFDM thresholds.

Our results complement prior multi-center mammography studies on calibration mismatch (6), acquisition parameter sensitivity (7), Canadian and European external triage (5,8), and meta-repository benchmarking (9,10). By testing source-calibrated frozen operating points alongside within-architecture fine-tuning, cluster-aware paired contrasts, two-stage source threshold uncertainty, and multi-country stress tests on a common cohort, this evaluation isolates threshold transportability failure from raw ranking performance and informs risk-benefit modeling for screening automation (33).

Key limitations govern interpretation. First, NLBS represents a single provincial screening cohort whose public DICOM calendar dates and patient identifiers are redacted, leaving unlinked longitudinal repeats unmerged across 5,868 clusters, while CMMD, LUMINA, IMDB, and MIAS serve strictly as non-screening stress tests. Second, expanded experiments were post-hoc extensions after inspecting primary NLBS outcomes, although predictions remained SHA-256 locked before label joining. Third, RSNA-supervised training used one random seed (seed 42), trust_b5 lacked target-site recalibration (12), and NYU Four-View evaluated one checkpoint rather than the 100-model ensemble (26); multi-seed repeats, component-level loss ablations, and leave-one-RSNA-site-out splits were not executed. Fourth, finite RSNA calibration size (97 cancers) produced wide two-stage nested sensitivity intervals, and 149 positive NLBS clusters preclude claiming universal clinical safety even for 151/151 observed detections. Finally, IMDB lacked longitudinal follow-up in 97.7% of noncancer labels with unverified independence across releases, MIAS lacked craniocaudal views, and no human-reader workflow comparison was performed.

In conclusion, high discrimination on source or external mammograms does not ensure that frozen source thresholds preserve high cancer sensitivity alongside meaningful noncancer dismissal in unseen screening hospitals. Rigorous external operating-point evaluation—assessing cancer retention, noncancer dismissal, cluster correlation, and threshold stability together—is essential before clinical triage deployment.

---

## Acknowledgments

*[Anonymized for peer review. Author confirmation required for nonauthor contributors, grant/compute support, external biostatistical review, and mandatory RSNA disclosure of AI-assisted writing and editing tools (tool name, version, creator, and access dates).]*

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

**Figure 1.** Study design and NL-Breast-Screening (NLBS) cohort construction. **(A)** Source-only training, Radiological Society of North America (RSNA) calibration, frozen 98%/95% threshold locking via SHA-256 before target outcome joining, primary external NLBS evaluation, and disclosed post-hoc expanded stress tests (Experiments 1–3). **(B)** NLBS record hierarchy reconciling 26,988 Digital Imaging and Communications in Medicine (DICOM) images across 5,997 case folders (6,430 folder-level subdirectories), 6,359 unique StudyInstanceUID examinations after merging 71 shared UIDs, 5,942 connected patient-like clusters, 6,184 four-view examinations (26,157 associated images; 24,736 canonical four-view inputs), and primary cohort reference outcomes (151 cancers in 149 positive clusters; 4,557 normal; 1,476 false-positive recalls).

**Figure 2.** Cancer sensitivity versus correct noncancer dismissal on the NLBS four-view cohort (N = 6,184; 151 cancers) at frozen RSNA 98% sensitivity thresholds. Each point represents one model configuration. The horizontal dashed line marks 98% observed target sensitivity. The x-axis shows specificity (TN / 6,033), representing the proportion of noncancer examinations correctly dismissed, rather than overall dismissal rate. Bubble size represents area under the receiver operating characteristic curve (AUROC).

**Figure 3.** Composition of examinations falling below each model's frozen RSNA 98% threshold on NLBS (N = 6,184). Bars separate noncancer examinations correctly dismissed (true negatives [TN]) from cancer-positive examinations incorrectly dismissed (false negatives [FN]). Total bar length represents the overall number of examinations dismissed.

**Figure 4.** Source-to-target comparison of model sensitivity and discrimination. RSNA two-fold out-of-fold (OOF) source estimates (N = 2,382; 97 cancers) are compared descriptively with NLBS external results (N = 6,184; 151 cancers). Source thresholds were selected on full RSNA val_calib and frozen before NLBS outcome evaluation.

**Figure 5.** Area under the receiver operating characteristic curve (AUROC) for the six primary model configurations on NLBS (N = 6,184), with 2,000-replicate cluster bootstrap 95% confidence intervals (CIs). The dashed vertical line indicates chance-level discrimination (0.50).

**Figure 6.** External-cohort discrimination and sensitivity at frozen RSNA 98% thresholds. **(A)** AUROC. **(B)** Cancer sensitivity. Panels show the six RSNA-supervised or RSNA-fine-tuned configurations (CE-only, TRUST-style, DINOv2 RSNA, ResNet-50 RSNA, GMIC RSNA-ft, and NYU RSNA-ft) rather than the original pretrained GMIC and NYU checkpoints evaluated in Figures 2–5. NLBS (N = 6,184) is the only external population-screening cohort; CMMD (N = 826 four-view) and LUMINA (N = 468) are diagnostic cohorts, IMDB (N = 223 strict r2 pathology-confirmed shown in panel; N = 1,663 exploratory) is a tertiary-oncology/diagnostic cohort with limited negative follow-up, and MIAS (N = 161 bilateral mediolateral oblique pairs) is a legacy digitized-film stress test. Unavailable model-cohort combinations (NYU Four-View on LUMINA and MIAS) are marked N/A. Cohorts are not pooled.

---

## Tables

### Table 1. Dataset and Cohort Characteristics

| Dataset & Study Period | Country | Clinical Role & Reference Standard | Images | Examinations / Pairs | Cancer-Positive | Non-Cancer | Linkage / Cluster Units | Role in Study | Screening Dismissal Permitted? |
|---|---|---|---|---:|---:|---:|---|---|---|
| **RSNA** (2013–2020 US; 2013–2015 AU) | USA / Australia | Organized screening; 1-y biopsy-confirmed cancer | 54,706 | 11,913 (val_calib: 2,382) | 486 (val_calib: 97) | 11,427 (val_calib: 2,285) | 11,913 patients | Source training & calibration | No (source only) |
| **NLBS Full** (Pub 2025; dates redacted) | Canada | Provincial screening; pathology + workup/FU | 26,988 (5,997 folders; 6,430 subdirs) | 6,359 unique StudyUIDs | 151 | 6,208 | 5,942 clusters (149 pos) | Secondary sensitivity | Yes (view-agnostic only) |
| **NLBS 4-View** (Pub 2025; dates redacted) | Canada | Provincial screening; 151 pos, 4,557 normal, 1,476 FP recall | 26,157 assoc / 24,736 canonical | 6,184 | 151 | 6,033 | 5,868 clusters (149 pos) | **Primary external** | **Yes (ONLY primary cohort)** |
| **CMMD** (Jul 2012–Jan 2016) | China | Biopsy-enriched diagnostic; 100% pathology | 5,202 | 1,775 / 826 (4-view) | 1,310 / 765 | 465 / 61 | 1,775 / 826 cases | Secondary stress test | No |
| **LUMINA** (Pub 2026; dates unstated) | Turkey | Multi-vendor diagnostic; 100% pathology | 1,285 evaluated (of 1,824) | 468 | 218 | 250 | 468 cases | Secondary stress test | No |
| **IMDB 4-View FFDM** (Rel 2026; r1 2020) | India | Tertiary oncology / diagnostic; A path, B mixed* | 6,660 (of 12,674) | 1,665 (r1: 304; r2: 1,361)* | 252 (+1 ambig) | 1,411 (32 path; 1,379 no FU; +1 ambig) | 582 suffix overlaps (0 StudyUID overlap); independence unverified | Secondary stress test | No |
| **MIAS v1.21** (1994) | UK | Legacy digitized film; historical truth labels | 322 | 161 MLO pairs | 52 | 109 (56 benign, 53 normal) | 161 pairs | Secondary stress test | No |

*Note.—*NLBS = NL-Breast-Screening; RSNA = Radiological Society of North America; CMMD = Chinese Mammography Database; IMDB = Indian Mammography DataBase; MIAS = Mammographic Image Analysis Society; FFDM = full-field digital mammography; FP = false-positive recall; FU = follow-up; MLO = mediolateral oblique. RSNA age: mean 58.6 ± 9.9 years (range, 26–89; 11,905 recorded). NLBS 4-view age: mean 59.8 ± 7.0 years (range, 45–83; 6,030 recorded). \*IMDB Analysis A (N = 284: 61 r1 + 223 r2) includes pathology-confirmed cases only; Analysis B (N = 1,663: 304 r1 + 1,359 r2) excludes two ambiguous cases.

### Table 2. Model Configurations and Evaluation Protocols

| Model ID | Model Family | Pretraining Source | RSNA Training / Fine-Tuning | RSNA Threshold Calibration | Input Spec & View Aggregation | Experiment Group |
|---|---|---|---|---|---|---|
| ce_b5 | Mammo-CLIP EffNet-B5 | UPMC Mammo-CLIP | Full RSNA train (BCE) | Yes (val_calib) | 1520x912; exam max | Primary (Stratum A) + Exp 3 |
| trust_b5 | Mammo-CLIP EffNet-B5 | UPMC Mammo-CLIP | Full RSNA train (Focal + Dynamic Dismissal) | Yes (val_calib) | 1520x912; exam max | Primary (Stratum A) + Exp 3 |
| dinov2_rsna | DINOv2 ViT-S/14 | LVD-142M (frozen) | RSNA train linear head (BCE) | Yes (val_calib) | 518x518; exam max | Primary (Stratum A) + Exp 3 |
| resnet50_rsna | ResNet-50 | ImageNet-1K | Full RSNA train fine-tune (BCE) | Yes (val_calib) | 854x512; exam max | Primary (Stratum A) + Exp 3 |
| gmic_pretrained | GMIC (ResNet-18) | NYU (229,426 exams) | None | Primary only (Cat C in Exp 2) | 2944x1920; exam max | Primary (Stratum B) + Exp 2 |
| nyu_fourview_pretrained | NYU Four-View CNN | NYU (229,426 exams) | None | Primary only (Cat C in Exp 2) | 2677x1942 / 2974x1748; max(L, R) | Primary (Stratum B) + Exp 2 |
| gmic_rsna_finetuned | GMIC (ResNet-18) | NYU (229,426 exams) | Partial RSNA train fine-tune | Yes (val_calib) | 2944x1920; exam max | Exp 1 + Exp 3 |
| nyu_fourview_rsna_finetuned | NYU Four-View CNN | NYU (229,426 exams) | Head-only RSNA train fine-tune | Yes (val_calib) | 2677x1942 / 2974x1748; max(L, R) | Exp 1 + Exp 3 |
| glam_pretrained | NYU GLAM | NYU (2010–2017) | None | None (Category C) | 1152x896; exam max | Exp 2 |
| end2end_cbis_ddsm | Shen End2End ResNet-50 | CBIS-DDSM (film) | None | None (Category C) | 1152x896; exam max | Exp 2 |

*Note.—*BCE = binary cross-entropy; Cat C = Category C (threshold-independent AUROC/AUPRC only); EffNet = EfficientNet; Exp = Experiment; GMIC = Globally-Aware Multiple Instance Classifier; NYU = New York University; UPMC = University of Pittsburgh Medical Center. View-agnostic models evaluated all associated DICOM images (26,157 in primary NLBS four-view); NYU Four-View models evaluated 24,736 canonical four-view inputs with 10 test-time augmentations.

### Table 3. Primary NLBS Four-View Six-Model Results at Frozen RSNA 98% Sensitivity Thresholds (N = 6,184; 151 Cancers, 6,033 Non-Cancer)

| Model | AUROC (95% CI) | AUPRC (95% CI) | TP / FN / TN / FP | Sensitivity, % (95% CI)* | Cluster Sens (149), %† | Specificity, % (95% CI) | Overall Dismissal, % (95% CI) | CP99 UB, % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ce_b5 | 0.7089 (0.6668, 0.7463) | 0.0548 (0.0418, 0.0764) | 136 / 15 / 1,870 / 4,163 | 90.07 (85.00, 94.33) | 89.93 (134/149) | 31.00 (29.75, 32.17) | 30.48 (29.26, 31.65) | 1.41 |
| trust_b5 | 0.7040 (0.6617, 0.7423) | 0.0539 (0.0409, 0.0747) | 128 / 23 / 2,424 / 3,609 | 84.77 (78.72, 90.23) | 84.56 (126/149) | 40.18 (38.91, 41.48) | 39.57 (38.31, 40.83) | 1.50 |
| dinov2_rsna | 0.6299 (0.5861, 0.6710) | 0.0425 (0.0320, 0.0628) | 148 / 3 / 595 / 5,438 | 98.01 (95.45, 100.00) | 97.99 (146/149) | 9.86 (9.09, 10.61) | 9.67 (8.91, 10.40) | 1.67 |
| resnet50_rsna | 0.6452 (0.5935, 0.6941) | 0.1039 (0.0656, 0.1597) | 147 / 4 / 327 / 5,706 | 97.35 (94.48, 99.38) | 97.32 (145/149) | 5.42 (4.83, 6.01) | 5.35 (4.77, 5.95) | 3.47 |
| gmic_pretrained | 0.8541 (0.8187, 0.8874) | 0.3437 (0.2660, 0.4240) | 147 / 4 / 1,497 / 4,536 | 97.35 (94.44, 99.39) | 97.32 (145/149) | 24.81 (23.65, 25.93) | 24.27 (23.13, 25.38) | 0.77 |
| nyu_fourview_pretrained | 0.7925 (0.7551, 0.8280) | 0.1490 (0.1066, 0.2118) | 151 / 0 / 120 / 5,913 | 100.00 (100.00, 100.00)* | 100.00 (149/149) | 1.99 (1.64, 2.37) | 1.94 (1.59, 2.31) | 3.76 |

*Note.—*CIs are 2,000-replicate cluster bootstrap intervals over split_cluster_id (5,868 clusters), conditional on frozen RSNA val_calib thresholds. AUROC = area under the receiver operating characteristic curve; AUPRC = area under the precision-recall curve; TP = true positive; FN = false negative; TN = true negative; FP = false positive; Sens = sensitivity; Specificity = TN / 6,033; Overall Dismissal = (TN + FN) / 6,184; CP99 UB = one-sided 99% Clopper-Pearson upper bound on cancer prevalence among dismissed examinations. \*Exact two-sided Clopper-Pearson 95% binomial CIs (CP95) for examination sensitivity: ce_b5 (84.15, 94.33), trust_b5 (78.03, 90.09), dinov2_rsna (94.30, 99.59), resnet50_rsna (93.36, 99.27), gmic_pretrained (93.36, 99.27), and nyu_fourview_pretrained (97.59, 100.00). †Cluster-level retention requires every cancer-positive exam in a positive cluster to be retained (N = 149; NYU exact CP95: 97.55, 100.00).

### Table 4. Training-Regime, Cluster-Aware Paired Contrasts, and Pretrained Strategy Analyses on NLBS (N = 6,184)

| Panel & Comparison | AUROC or ΔAUROC (95% CI) | Sens, % or ΔSens, pp (95% CI) | Sens Cluster P (Holm)* | Spec, % or ΔSpec, pp (95% CI) | Overall Dismissal or ΔDis, pp (95% CI) | Dis Cluster Z Holm P† |
|---|---|---|---|---|---|---|
| **Panel A: Within-Architecture RSNA Fine-Tuning (Exp 1)** | | | | | | |
| gmic_pretrained vs gmic_rsna_finetuned | 0.8541 vs 0.8624 | 97.35 (147) vs 96.03 (145) | — | 24.81 vs 33.88 | 24.27 vs 33.15 | — |
| nyu_fourview_pretrained vs nyu_fourview_rsna_finetuned | 0.7925 vs 0.7846 | 100.00 (151) vs 96.69 (146) | — | 1.99 vs 14.97 | 1.94 vs 14.68 | — |
| **Panel B: Cluster-Aware Paired Contrasts (Frozen 98%)** | | | | | | |
| ce_b5 minus trust_b5 (shared backbone) | +0.0049 (+0.0005, +0.0090) | +5.30 (+1.90, +9.15) | 0.0078 (0.074) | -9.18 (-9.91, -8.48) | -9.09 (-9.79, -8.40) | 2.02 x 10^-120 |
| gmic_pretrained minus ce_b5 | +0.1452 (+0.1014, +0.1866) | +7.28 (+2.61, +12.27) | 0.0074 (0.074) | -6.18 (-7.53, -4.82) | -6.21 (-7.54, -4.86) | 6.14 x 10^-19 |
| gmic_pretrained minus nyu_fourview_pretrained | +0.0617 (+0.0264, +0.0971) | -2.65 (-5.56, -0.61) | 0.125 (0.75) | +22.82 (+21.66, +23.94) | +22.33 (+21.20, +23.43) | 1.05 x 10^-258 |
| **Panel C: Threshold-Independent Pretrained (Exp 2, Cat C)** | | | | | | |
| gmic_pretrained minus glam_pretrained | +0.0535 (+0.0257, +0.0801) | N/A | N/A | N/A | N/A | N/A |
| gmic_pretrained minus end2end_cbis_ddsm | +0.3249 (+0.2653, +0.3823) | N/A | N/A | N/A | N/A | N/A |
| glam_pretrained minus end2end_cbis_ddsm | +0.2714 (+0.2146, +0.3291) | N/A | N/A | N/A | N/A | N/A |
| nyu_fourview_pretrained minus end2end_cbis_ddsm | +0.2633 (+0.2077, +0.3200) | N/A | N/A | N/A | N/A | N/A |
| **Panel D: Missed-Cancer Overlap (Frozen 98%, 151 Cancers)** | | | | | | |
| All 6 primary configurations | — | 121/151 retained by all; 30/151 missed by >=1 | — | — | ce_b5/trust_b5 Jaccard = 0.652 | dinov2_rsna 3 misses disjoint (Jaccard = 0.000) |

*Note.—*AUROC = area under the receiver operating characteristic curve; Sens = sensitivity; Spec = specificity; Dis = overall dismissal; pp = percentage points; Cat C = Category C. Paired point estimates in Panel B report exact observed sample differences with 2,000-replicate paired cluster-bootstrap 95% CIs (seed 42; 5,868 clusters); Panel C ΔAUROC estimates match exp2_summary.json. \*Exact within-cluster sign-flip randomization across 149 positive clusters, Holm-Bonferroni adjusted across all 15 pairs. †Cluster-adjusted paired Z test accounting for intra-cluster design effects (DEFF, 1.016–1.124), corroborated by 50,000-replicate within-cluster permutation (all P_perm <= 2.0 x 10^-5), Holm-adjusted across 15 pairs.
