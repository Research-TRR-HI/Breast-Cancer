# Paper 1 — Full Manuscript Draft (v2.2.4)

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Governing Research Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Anonymized Abbreviated Title Page

**Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort

**Short Running Title:** Source-Calibrated Mammography AI External Triage

**Article Type:** Original Research

**Summary Statement:** **Across 6,184 Canadian screening examinations, only two of six source-calibrated models achieved at least 98% observed cancer sensitivity, with overall dismissal rates of 1.94% and 9.67%.**

**Key Points:**
- High discrimination did not ensure frozen threshold transportability: pretrained Globally-Aware Multiple Instance Classifier achieved an area under the receiver operating characteristic curve of 0.8541 yet missed four of 151 cancers at its source cutoff, whereas source fine-tuning increased overall dismissal at the cost of additional missed cancers.
- Cross-model missed-cancer failure patterns diverged across architectures, with 121 of 151 cancers retained by all six models, substantial error overlap between Mammography Contrastive Language-Image Pretraining configurations (Jaccard 0.652), and three disjoint misses from self-supervised DINOv2 (Jaccard 0.000).
- Unpooled external stress tests exposed distinct cohort failure mechanisms: downward score shifts on Chinese diagnostic mammograms, variable ranking on Turkish diagnostic studies, near-chance discrimination on Indian oncology cases, and score collapse on United Kingdom digitized film.

**Keywords:** Breast cancer screening, Mammography, Artificial intelligence, External validation, Triage

**Abbreviations:**
- AI = artificial intelligence
- AUPRC = area under the precision-recall curve
- AUROC = area under the receiver operating characteristic curve
- CI = confidence interval
- GMIC = Globally-Aware Multiple Instance Classifier
- NLBS = NL-Breast-Screening
- NYU = New York University
- RSNA = Radiological Society of North America

---

## Abstract

**Purpose:** To evaluate whether source-calibrated mammography artificial intelligence (AI) models preserve cancer sensitivity while dismissing noncancer examinations externally.

**Materials and Methods:** This retrospective study evaluated six primary configurations—four trained on Radiological Society of North America (RSNA) data (8,339 training, 1,192 training-calibration patients; USA 2013–2020, Australia 2013–2015) and two pretrained—plus four expansions. Thresholds targeting 98% sensitivity were frozen on RSNA validation-calibration data (2,382 patients; 97 cancers). Primary testing used Canadian NL-Breast-Screening (NLBS; published 2025, dates redacted; age, 59.8 years ± 7.0 [45–83; n = 6,030]; sex unrecorded) four-view studies (6,184 studies; 5,868 clusters; 151 cancers). Secondary cohorts were Chinese (2012–2016; 826), Turkish (2026; 468), Indian (2026; 1,663), and UK film (1994; 161), unpooled. Uncertainty used cluster bootstrap, binomial, sign-flip, and cluster Z tests.

**Results:** On NLBS at 98% cutoffs, DINOv2 RSNA retained 148/151 cancers (98.01%; 9.67% [598/6,184] dismissal; area under the receiver operating characteristic curve [AUROC], 0.6299) and New York University (NYU) Four-View retained 151/151 (100.00%; 149/149 clusters; 1.94% [120/6,184] dismissal; AUROC, 0.7925). Pretrained Globally-Aware Multiple Instance Classifier (GMIC) had highest AUROC (0.8541 [95% confidence interval {CI}: 0.8187, 0.8874]) at 97.35% sensitivity (147/151; 24.27% dismissal). Cross-entropy and dynamic-dismissal EfficientNet-B5 dismissed 30.48% and 39.57% with 90.07% (136/151) and 84.77% (128/151) sensitivity. Fine-tuning GMIC and NYU raised dismissal (33.15%, 14.68%) but cut sensitivity (96.03%, 96.69%). Secondary cohorts showed EfficientNet-B5 Chinese misses (45.36%–48.76%), Indian near-chance AUROC (0.5035–0.5515), and transformer/GMIC film collapse (7.69%–15.38%).

**Conclusion:** High discrimination alone does not ensure frozen mammography AI thresholds preserve sensitivity and dismissal externally.

---

## Introduction

Population mammography screening reduces breast cancer mortality, yet radiologists must interpret large volumes of normal examinations to detect a small fraction of cancers (1). Artificial intelligence (AI) systems have therefore been proposed to triage low-suspicion studies and potentially dismiss noncancer examinations from manual review (2). Recent randomized and retrospective studies show that AI-supported screening can reduce reading workload without sacrificing cancer detection when embedded within controlled clinical workflows (3–5).

However, reliable triage requires two distinct capabilities. First, a model must rank cancer-positive examinations above noncancer examinations. Second, when a fixed decision threshold selected at a source hospital is applied unchanged at an unseen hospital, the model must still retain nearly every cancer while correctly dismissing a meaningful proportion of noncancer examinations. Retaining almost all examinations preserves sensitivity with negligible workload reduction, whereas dismissing many examinations at the expense of missed cancers is clinically unacceptable.

Previous multi-center studies show that mammography AI performance shifts across scanners, clinical populations, and calibration cohorts (6–10). Prior benchmarks have focused predominantly on discrimination metrics such as area under the receiver operating characteristic curve (AUROC), evaluated target-recalibrated thresholds, or tested commercial triage systems with proprietary cutoffs (8–10). Unlabeled acquisition-alignment approaches have also been investigated (11), whereas the Threshold-Recalibrated Uncertainty-Safe Training (TRUST) preprint evaluated calibration using 20% labeled target-site data (12). Less is known about how materially different model families—vision-language backbones, self-supervised vision transformers, standard convolutional neural networks (CNNs), and pretrained specialist models—behave when source-calibrated operating thresholds are transferred strictly without target labels to an external screening cohort and diverse clinical stress tests.

We investigated whether existing mammography AI models can reliably dismiss noncancer examinations in unseen hospitals under zero-target-label transfer. Using fixed thresholds calibrated solely on the Radiological Society of North America (RSNA) Screening Mammography dataset (13,14), we evaluated six primary and four expanded configurations on the Canadian NL-Breast-Screening (NLBS) cohort (15) alongside unpooled diagnostic, tertiary-oncology, and digitized-film cohorts from four countries (16–21). We hypothesized that strong source or external discrimination would not automatically preserve high-sensitivity operating points after transfer and that architectures would exhibit distinct error profiles.

---

## Materials and Methods

### Study Design, Timeline Disclosure, and Ethics

This retrospective computational evaluation analyzed previously described public cohorts, with original dataset publications cited below, and involved no new participant recruitment or clinical intervention (experiments and statistics run by the two computer science authors [2 y machine learning experience, university statistics coursework]; no external biostatistician or human-reader workflow study). Original releases documented ethical oversight (NLBS Health Research Ethics Board 2025.020 [15]; IMDB All India Institute of Medical Sciences Institutional Ethics Committee AIIMSA1985/06.08.2024 [19]); authors obtained no separate local ethics approval, exemption, or waiver. Each cohort comprised all eligible examinations meeting criteria; no a priori power calculation was performed.

Expansion followed a post-hoc sequence: CE-only and TRUST-style NLBS evaluation (November 20, 2026); four additional primary models (November 24, 2026); Experiments 1–3 thereafter. Target outcomes never entered training, fine-tuning, selection, or calibration, and predictions/dismissal flags were SHA-256 locked before outcome joining; however, post-hoc model expansion was informed by prior target outcomes.

### Datasets, Cohorts, and Reference Standards

RSNA (54,706 images; 11,913 women, USA [2013–2020] and Australia [2013–2015]; 1-y biopsy screening; age 58.6 ± 9.9 y [26–89; n = 11,905]) split patient-wise into training (8,339; 340 cancers), training-calibration (1,192; 49 cancers; checkpoint selection), and validation-calibration (val_calib, 2,382; 97 cancers; threshold selection and cross-fitting) (13,14). NLBS (published 2025; Digital Imaging and Communications in Medicine [DICOM] dates/PatientID redacted) was the sole external screening cohort (pathology cancers, false-positive recalls, negative controls) (15): 26,988 images in 5,997 folders (6,430 subdirectories; 71 shared study identifiers merged) yielded 6,359 studies (151 cancers) in 5,942 Union-Find clusters (149 positive; not verified individuals). Excluding 175 incomplete studies left 6,184 four-view studies in 5,868 clusters (151 cancers, 149 clusters; 4,557 normal; 1,476 false-positive recalls; 6,181/6,184 [99.95%] GE Medical Systems, 3 Siemens; age 59.8 ± 7.0 y [45–83; n = 6,030]; sex unrecorded; 26,157 associated, 24,736 canonical images).

Unpooled stress tests were biopsy-confirmed Chinese Mammography Database (CMMD; 2012–2016; 1,775 studies; 826 four-view: 765 malignant, 61 benign) (16,17), pathology-confirmed Turkish multi-vendor LUMINA (2026; 1,285/1,824 images; 468 studies: 218 malignant; no four-view) (18), Indian Mammography DataBase (IMDB; 2026, r1 2020; 1,665 four-view studies: pathology Analysis A [284: 252 malignant, 32 benign] vs exploratory Analysis B [1,663; 1,379/1,411 noncancer lacked follow-up]; r1 [304] and r2 [1,361] analyzed separately and exploratorily combined given 582 numeric-suffix overlaps without study-identifier overlap) (19), and UK Mammographic Image Analysis Society film (MIAS v1.21; 1994; 161 bilateral mediolateral oblique pairs; historical labels; 0 craniocaudal views) (20,21). Neither missing follow-up nor BI-RADS defined status; NYU Four-View required four views.

### Models, Preprocessing, and Frozen Calibration

Ten configurations spanned Stratum A (RSNA-supervised, seed 42: frozen Mammography Contrastive Language-Image Pretraining [Mammo-CLIP] EfficientNet-B5 heads at fixed epoch 20 with binary cross-entropy [`ce_b5`] (22) or cross-entropy/focal/dismissal loss [`trust_b5`] without target recalibration (12); frozen `dinov2_rsna` linear probe (23); full `resnet50_rsna` (24)), Stratum B (New York University [NYU]-pretrained without RSNA training: Globally-Aware Multiple Instance Classifier [`gmic_pretrained`] (25), single-checkpoint `nyu_fourview_pretrained` (26)), Experiment 1 (`gmic_rsna_finetuned`, `nyu_fourview_rsna_finetuned`), Experiment 2 Category C discrimination (Global-Local Activation Maps [`glam_pretrained`] (27), film-trained `end2end_cbis_ddsm` (28) without arbitrary cutoffs), and Experiment 3 (Table 2; Supplement S1).

DICOMs used modality/value-of-interest lookup tables and monochrome inversion (MIAS rotated upright). Stratum A mirrored right breasts, segmented foreground (0 NLBS fallbacks), quantized uint16, and resized (1520x912; 518x518; 854x512). NYU, GMIC, and GLAM aligned chest walls and z-scored inputs (2944x1920 for GMIC/GLAM; 2677x1942 or 2974x1748 for NYU Four-View with 10 test-time augmentations, seed 0), taking exam max; view-agnostic (26,157 images) and NYU Four-View (24,736) pipelines matched by study (Supplement S1). On val_calib (`C = 97` cancers), thresholds targeting recall `r` (`0.98`, `0.95`) selected index `k = C - ceil(r * C)` (0-based; second smallest for 98%; retaining `score >= tau`, dismissing `score < tau`), frozen before NLBS outcome joining (half-precision replay shifted cutoffs <=0.00002; zero NLBS triage changes).

### Statistical Analysis

Primary exam outcomes were AUROC, area under the precision-recall curve (AUPRC), sensitivity (TP/[TP+FN]), specificity (TN/[TN+FP]), overall dismissal ([TN+FN]/N), false omission rate (FOR = FN/[TN+FN]), and missed cancers; cluster sensitivity required all positive exams per cluster (`N = 149`) retained. Conditional 95% confidence intervals (CIs) used 2,000-replicate `split_cluster_id` bootstrap (seed 42; zero-miss intervals suppressed). One-sided 99% Clopper-Pearson FOR bounds assumed independent dismissed exams (29), alongside 99% positive-cluster miss bounds (`N = 149`). Two-stage nested bootstrap (2,000 replicates) propagated RSNA cutoff variance without target leakage. Paired contrasts used unadjusted shared cluster-bootstrap 95% CIs, within-cluster sign-flip permutation (149 positive clusters; independent clusters, symmetric null) for sensitivity, and Obuchowski cluster-adjusted Z tests (`5,868` clusters; log10 survival + Holm across 15 pairs, alpha = 0.05) (30) plus 50,000-permutation checks (`<= 0.00002`) for dismissal. Median shifts and Kolmogorov-Smirnov (KS) D were descriptive. Analyses used Python 3.12.10 (SciPy 1.17.1, NumPy 2.5.3, scikit-learn 1.9.0; Supplement S2) per CLAIM 2024, STARD-AI 2025, and STROBE (31–33). Source code for preprocessing, evaluation, and statistical analysis is available at https://github.com/Research-TRR-HI/Breast-Cancer (analyses correspond to code revision f85284802d82e756c10f8516c9a00c664d211e81).
---

## Results

### Cohort Characteristics and Source Calibration

Table 1 and Figure 1B summarize all cohorts and linkage units. On RSNA val_calib (2,382 patients; 97 cancers), two-fold out-of-fold AUROC ranged from 0.6302 (dinov2_rsna) to 0.8301 (gmic_pretrained) among primary models and reached 0.8570 for gmic_rsna_finetuned; frozen RSNA 98% and 95% thresholds appear in Supplementary Table S1 (98% cutoffs: 0.096193 [ce_b5], 0.179548 [trust_b5], 0.183436 [dinov2_rsna], 0.000993 [resnet50_rsna], 0.028874 [gmic_pretrained], 0.021428 [nyu_fourview_pretrained], 0.130208 [gmic_rsna_finetuned], and 0.047732 [nyu_fourview_rsna_finetuned]).

### Primary Six-Model NLBS Evaluation

On the primary NLBS four-view cohort (6,184 examinations; 5,868 clusters; 151 cancers; 6,033 noncancer), models diverged sharply between cancer retention and noncancer dismissal (Table 3, Figure 2). Only two configurations met the 98% target: nyu_fourview_pretrained retained all 151/151 cancers (100.00%; exact binomial 95% CI: 97.59%, 100.00%; degenerate bootstrap interval) while dismissing 120/6,184 examinations (1.94%; specificity, 1.99% [120/6,033]), whereas dinov2_rsna retained 148/151 cancers (98.01%; exact binomial 95% CI: 94.30%, 99.59%) while dismissing 598/6,184 (9.67%; specificity, 9.86% [595/6,033]).

Pretrained GMIC achieved the highest primary AUROC (0.8541 [95% CI: 0.8187, 0.8874]) and AUPRC (0.3437 [95% CI: 0.2660, 0.4240]) and dismissed 1,501/6,184 examinations (24.27%; specificity, 24.81% [1,497/6,033]), yet missed 4/151 cancers (97.35% sensitivity). ResNet-50 RSNA likewise retained 147/151 cancers (97.35%) while dismissing 331/6,184 (5.35%; specificity, 5.42% [327/6,033]). Cross-entropy and TRUST-style EfficientNet-B5 achieved larger overall dismissal (30.48% [1,885/6,184] and 39.57% [2,447/6,184]) and specificity (31.00% and 40.18%) at substantial cancer-retention cost: ce_b5 missed 15 cancers (90.07% sensitivity [136/151]) and trust_b5 missed 23 (84.77% sensitivity [128/151]) (Figure 3).

Examination-level false omission rates ranged from 0.00% (0/120; degenerate bootstrap interval; independence-assumed one-sided 99% Clopper-Pearson upper bound, 3.76%) for nyu_fourview_pretrained and 0.27% (4/1,501; cluster 95% CI: 0.06%, 0.57%; examination upper bound, 0.77%) for gmic_pretrained to 0.80% (15/1,885; 95% CI: 0.43%, 1.21%) for ce_b5, 0.94% (23/2,447; 95% CI: 0.58%, 1.34%) for trust_b5, and 1.21% (4/331; 95% CI: 0.29%, 2.54%; examination upper bound, 3.47%) for resnet50_rsna. Evaluated separately at the positive-cluster unit (N = 149 clusters), nyu_fourview_pretrained retained 149/149 positive clusters (100.00%; cluster-miss 99% upper bound, 3.04%), dinov2_rsna retained 146/149 (97.99%; upper bound, 6.58%), gmic_pretrained and resnet50_rsna retained 145/149 (97.32%; upper bound, 7.59%), ce_b5 retained 134/149 (89.93%), and trust_b5 retained 126/149 (84.56%). Two-stage nested bootstrap substantially widened sensitivity CIs (e.g., gmic_pretrained: 89.37%–99.37%; ce_b5: 73.51%–98.73%) (Supplementary Table S2). Patterns persisted in full-cohort (N = 6,359) and cluster-collapsed (N = 5,868) analyses (Supplementary Table S3).

### Source-to-Target Differences and Score Shifts

Descriptively comparing RSNA out-of-fold estimates with NLBS results exposed threshold-transfer divergence (Figures 4 and 5). Among cancer-positive examinations, ce_b5 and trust_b5 shifted sharply downward on NLBS (median score shifts: -0.2365 and -0.1991; descriptive KS D = 0.5538 and 0.5649) (Supplementary Figure S6), pulling cancers below frozen thresholds. Conversely, nyu_fourview_pretrained shifted negligibly (-0.0040; KS D = 0.0662), while gmic_pretrained shifted upward (+0.1440; KS D = 0.1970).

### Training-Regime, Cross-Model, and Pretrained Strategy Analyses

#### Within-architecture training-regime comparisons

In Experiment 1 (Table 4, Supplementary Figure S2), RSNA fine-tuning of GMIC slightly improved NLBS AUROC (0.8541 to 0.8624 [95% CI: 0.8273, 0.8954]) and increased overall dismissal (24.27% [1,501/6,184] to 33.15% [2,050/6,184]; specificity, 33.88% [2,044/6,033]), but reduced sensitivity from 97.35% (4 missed) to 96.03% (145/151; 6 missed; 143/149 clusters [95.97%]). Fine-tuning NYU Four-View slightly lowered AUROC (0.7925 to 0.7846) and raised overall dismissal (1.94% [120/6,184] to 14.68% [908/6,184]; specificity, 14.97% [903/6,033]), while sensitivity declined from 100.00% (0 missed) to 96.69% (146/151; 5 missed; 144/149 clusters [96.64%]).

#### Cross-model paired contrasts and missed-cancer overlap

Across 15 NLBS pairs (Table 4, Supplementary Table S7), ce_b5 exceeded trust_b5 on the shared Mammo-CLIP backbone by +0.0049 AUROC (95% CI: +0.0005, +0.0090) and +5.30 percentage points sensitivity (+1.90, +9.15; cluster sign-flip permutation nominal P = 0.0078, Holm P = 0.074; 8 vs 0 retained), while dismissing 9.09 percentage points fewer studies (-9.79, -8.40; cluster Z = -23.42, log-domain Holm P = 2.02 x 10^-120). Pretrained GMIC exceeded ce_b5 by +0.1452 AUROC (+0.1014, +0.1866) and +7.28 percentage points sensitivity (+2.61, +12.27; permutation nominal P = 0.0074, Holm P = 0.074) with 6.21 percentage points lower dismissal (Holm P = 6.14 x 10^-19); unadjusted cluster-bootstrap sensitivity CIs excluded zero for both pairs while Holm-adjusted P = 0.074 reflected 15-pair multiplicity control. Pretrained GMIC exceeded pretrained NYU Four-View by +0.0617 AUROC (+0.0264, +0.0971), with -2.65 percentage points sensitivity difference (permutation nominal P = 0.125, Holm P = 0.75) and +22.33 percentage points dismissal (Z = 34.43, Holm P = 1.05 x 10^-258). Across all 15 overall-dismissal comparisons, design effects ranged from 1.016 to 1.124 (all cluster Z Holm P <= 2.21 x 10^-19; three pairs < 1e-300; unadjusted 50,000-permutation P <= 0.00002). Contrasts between trust_b5 and dinov2_rsna, resnet50_rsna, gmic_pretrained, and nyu_fourview_pretrained remained significant for cancer retention after Holm adjustment (P <= 0.0017).

Of 151 NLBS cancers, 121 (80.13%) were retained by all six primary models and 30 (19.87%) were missed by at least one (Table 4, Supplementary Figure S5). Misses overlapped substantially between ce_b5 and trust_b5 (Jaccard, 0.652 at 98% and 0.903 at 95%), whereas dinov2_rsna's three misses were disjoint from all other models (Jaccard, 0.000).

#### Threshold-independent pretrained comparisons

In Experiment 2 (Category C on NLBS, N = 6,184), NYU-pretrained models outperformed the CBIS-DDSM digitized-film CNN (end2end_cbis_ddsm AUROC, 0.5292 [95% CI: 0.4796, 0.5783]): gmic_pretrained (0.8541; ΔAUROC, +0.3249 [+0.2653, +0.3823]), glam_pretrained (0.8006; +0.2714 [+0.2146, +0.3291]), and nyu_fourview_pretrained (0.7925; +0.2633 [+0.2077, +0.3200]) (Table 4, Supplementary Table S4).

### Secondary External Stress Tests and Failure Mechanisms

Across four non-screening cohorts (Figure 6, Supplementary Tables S5–S6), failure modes diverged by context. On diagnostic CMMD (N = 826 four-view; 765 cancers), downward shifts reduced ce_b5 and trust_b5 sensitivity to 48.76% (373/765) and 45.36% (347/765) despite AUROC 0.6414 and 0.6474, whereas gmic_rsna_finetuned achieved 0.7059 AUROC (96.86% sensitivity [741/765]) on CMMD and 0.7426 AUROC (93.58% [204/218]) on LUMINA (N = 468). On IMDB (predominantly oncology follow-up), all models fell to near-chance discrimination in Analysis A (N = 284; AUROC, 0.5035–0.5515) and Analysis B (N = 1,663; AUROC, 0.5102–0.5444), flagging nearly every examination. On digitized-film MIAS (161 pairs; 52 cancers), all five eligible models collapsed (AUROC, 0.4486–0.5567; dinov2_rsna 7.69% [4/52], gmic_rsna_finetuned 15.38% [8/52] sensitivity).

---

## Discussion

In this retrospective multi-cohort benchmark, mammography AI models calibrated to 98% sensitivity on a single source dataset did not maintain high cancer retention alongside substantial noncancer dismissal when transferred unchanged to an unseen Canadian screening cohort. Across six primary configurations on NLBS, models polarized along a steep trade-off: configurations retaining at least 98% of cancers (nyu_fourview_pretrained at 100.00% and dinov2_rsna at 98.01%) dismissed under 10% of examinations (1.94% and 9.67%), whereas configurations dismissing 24%–40% of studies (gmic_pretrained, ce_b5, trust_b5) missed 4 to 23 of 151 cancers.

These findings clarify why discrimination and overall dismissal rate cannot substitute for evaluating operating-point sensitivity and specificity together. Overall dismissal ([TN+FN]/N) aggregates correctly dismissed noncancer studies with missed cancers, whereas specificity (TN/[TN+FP]) isolates noncancer rule-out. Although trust_b5 dismissed 39.57% of studies, missing 23 cancers (84.77% sensitivity) is unsuitable for screening triage; conversely, gmic_pretrained achieved high discrimination (0.8541 AUROC) yet still dropped below its frozen threshold on four cancers (97.35% sensitivity). Simulated retrospective dismissal therefore cannot establish prospective clinical safety or net workload benefit without human-reader workflow validation.

Our observations extend prior multi-center mammography research on calibration mismatch (6), acquisition parameter sensitivity (7), Canadian and European external evaluation (5,8), and meta-repository benchmarking (9,10). Whereas TRUST investigated site-specific recalibration using 20% labeled target examinations (12) and acquisition-alignment methods adjusted scanner features without labels (11), our zero-target-label transfer benchmark directly exposes how raw score distributions shift across model families and how those shifts degrade fixed thresholds even when ranking appears preserved. These findings inform formal risk-benefit modeling for screening automation (34).

Architectural and training-regime differences explain the divergent external profiles. NYU Four-View and GMIC benefitted from large multi-institution mammography pretraining, yet RSNA fine-tuning altered score distributions rather than guaranteeing safer rule-out, trading cancer retention for higher dismissal in Experiment 1. Across 149 positive clusters, within-cluster sign-flip permutation showed that ce_b5 retained eight more cancers than trust_b5 on the identical Mammo-CLIP backbone (nominal P = 0.0078, Holm P = 0.074), while intra-cluster design effects inflated paired dismissal variance by up to 12.4%, confirming the necessity of Obuchowski-family cluster-adjusted inference (30). Disjoint misses between DINOv2 RSNA and Mammo-CLIP models suggest differing feature sensitivities, although multi-model ensemble safety remains untested.

Four external stress tests confirmed that failure mechanisms vary systematically with clinical spectrum and imaging physics. Biopsy-enriched CMMD induced downward score shifts that halved sensitivity for Mammo-CLIP configurations while preserving moderate ranking in GMIC; tertiary-oncology IMDB follow-up collapsed discrimination and triggered near-universal retention; and legacy digitized screen-film in MIAS collapsed full-field digital mammography thresholds entirely.

Key limitations govern interpretation. First, NLBS represents a single, 99.95% GE Medical Systems provincial screening cohort whose redacted DICOM dates and PatientIDs prevent full patient-level linkage across 5,868 connected clusters, while CMMD, LUMINA, IMDB, and MIAS serve strictly as non-screening stress tests with differing reference standards (including 97.7% unfollowed negative examinations and unverified cross-release independence in IMDB, and absent craniocaudal views in MIAS). Second, although primary analyses match at the 6,184-examination level, image-input pipelines differed between view-agnostic models (26,157 associated images) and NYU Four-View (24,736 canonical inputs), coupling architectural and preprocessing effects. Third, model expansion after initial November 20 and November 24, 2026 inspections was post hoc rather than prospectively preregistered, though thresholds stayed source-only and predictions remained SHA-256 locked before label joining. Fourth, RSNA training used a single seed (seed 42), Mammo-CLIP models trained frozen-backbone linear heads for fixed 20 epochs without validation-calibration early stopping, NYU Four-View used a single checkpoint without 100-model ensembling (26), trust_b5 excluded target recalibration (12), and component-level ablations were not run. Fifth, small RSNA calibration cancer counts (97 patients) widened two-stage nested sensitivity intervals, 149 positive NLBS clusters bound precision even for 151/151 observed detections (cluster-miss 99% upper bound, 3.04%), and no prospective human-reader or clinical workflow evaluation was performed.

In conclusion, strong source or external discrimination does not guarantee that frozen mammography AI thresholds preserve high cancer sensitivity alongside meaningful noncancer dismissal in unseen screening hospitals. Rigorous external operating-point evaluation—assessing cancer retention, noncancer dismissal, cluster correlation, post-hoc design constraints, and threshold stability together—is essential before clinical triage deployment.

---

## Acknowledgments

*[Authors, funding details, and repository identifiers anonymized for peer review.]* Both authors independently ran all cloud-computing experiments and statistical analyses (BSc in Computer Science and Engineering, 2 years Python and machine learning experience, university statistics coursework; no external biostatistician or nonauthor contributors). OpenAI ChatGPT (GPT-6.2; November–December 2026) assisted with literature research, methodology discussions, interpretation of results, manuscript drafting, language refinement, and journal formatting, and Google Gemini (Hydrogen; November–December 2026) assisted with software debugging and testing; both authors reviewed and verified the final manuscript, references, code, and results and accept full responsibility.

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
12. Hajishafiezahramini P, Hamilton M, Kendall E, Doyle G, Meruvia Pastor O. TRUST: threshold-recalibrated uncertainty-safe training for certified dismissal in breast cancer screening. *arXiv* preprint arXiv:2609.00300. 2026.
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
30. Obuchowski NA. On the comparison of correlated proportions for clustered data. *Stat Med*. 1998;17(13):1495–1507. doi:10.1002/(SICI)1097-0258(19980715)17:13<1495::AID-SIM863>3.0.CO;2-I
31. Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. *Radiol Artif Intell*. 2024;6(4):e240300. doi:10.1148/ryai.240300
32. Sounderajah V, Guni A, Liu X, et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nat Med*. 2025;31(10):3283–3289. doi:10.1038/s41591-025-03953-8
33. von Elm E, Altman DG, Egger M, Pocock SJ, Gøtzsche PC, Vandenbroucke JP. The Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) statement: guidelines for reporting observational studies. *PLoS Med*. 2007;4(10):e296. doi:10.1371/journal.pmed.0040296
34. Bernstein MH, Chung M, Yala A, Baird GL. A novel statistical framework for quantifying risks and benefits of AI automation in screening mammography. *PLoS Digit Health*. 2026;5(2):e0001231. doi:10.1371/journal.pdig.0001231

---

## Figure Legends

**Figure 1.** Study design and Newfoundland and Labrador Breast Screening (NL-Breast-Screening [NLBS]) cohort construction. **(A)** Source-only training, Radiological Society of North America (RSNA) calibration, frozen 98%/95% threshold locking via Secure Hash Algorithm 256-bit (SHA-256) before target outcome joining, primary external NLBS evaluation, and disclosed post-hoc expanded stress tests (Experiments 1–3). **(B)** NLBS record hierarchy reconciling 26,988 Digital Imaging and Communications in Medicine (DICOM) images across 5,997 case folders (6,430 folder-level subdirectories), 6,359 unique study instance unique identifier (StudyInstanceUID) examinations after merging 71 shared UIDs, 5,942 connected patient-like clusters, 6,184 four-view examinations (26,157 associated images; 24,736 canonical four-view inputs), and primary cohort reference outcomes (151 cancers in 149 positive clusters; 4,557 normal; 1,476 false-positive recalls).

**Figure 2.** Cancer sensitivity versus correct noncancer dismissal on the Newfoundland and Labrador Breast Screening (NL-Breast-Screening [NLBS]) four-view cohort (N = 6,184; 151 cancers) at frozen Radiological Society of North America (RSNA) 98% sensitivity thresholds. Each point represents one model configuration. The horizontal dashed line marks 98% observed target sensitivity. The x-axis shows specificity (true negatives [TN] / 6,033), representing the proportion of noncancer examinations correctly dismissed, rather than overall dismissal rate. Bubble size represents area under the receiver operating characteristic curve (AUROC).

**Figure 3.** Composition of examinations falling below each model's frozen Radiological Society of North America (RSNA) 98% threshold on the Newfoundland and Labrador Breast Screening (NL-Breast-Screening [NLBS]) cohort (N = 6,184). Bars separate noncancer examinations correctly dismissed (true negatives [TN]) from cancer-positive examinations incorrectly dismissed (false negatives [FN]). Total bar length represents the overall number of examinations dismissed.

**Figure 4.** Source-to-target comparison of model sensitivity and discrimination. Radiological Society of North America (RSNA) two-fold out-of-fold (OOF) source estimates (validation-calibration [val_calib] subset; N = 2,382; 97 cancers) are compared descriptively with Newfoundland and Labrador Breast Screening (NL-Breast-Screening [NLBS]) external results (N = 6,184; 151 cancers). Source thresholds were selected on full RSNA val_calib and frozen before NLBS outcome evaluation.

**Figure 5.** Area under the receiver operating characteristic curve (AUROC) for the six primary model configurations on the Newfoundland and Labrador Breast Screening (NL-Breast-Screening [NLBS]) four-view cohort (N = 6,184), with 2,000-replicate cluster bootstrap 95% confidence intervals (CIs). The dashed vertical line indicates chance-level discrimination (0.50).

**Figure 6.** External-cohort discrimination and sensitivity at frozen Radiological Society of North America (RSNA) 98% thresholds. **(A)** Area under the receiver operating characteristic curve (AUROC). **(B)** Cancer sensitivity. Panels show the six RSNA-supervised or RSNA-fine-tuned (ft) configurations: cross-entropy (CE)-only, Threshold-Recalibrated Uncertainty-Safe Training (TRUST)-style, self-supervised vision transformer (DINOv2) RSNA, Residual Network 50 (ResNet-50) RSNA, Globally-Aware Multiple Instance Classifier (GMIC) RSNA-ft, and New York University (NYU) Four-View RSNA-ft rather than the original pretrained GMIC and NYU checkpoints evaluated in Figures 2–5. Newfoundland and Labrador Breast Screening (NL-Breast-Screening [NLBS]; N = 6,184) is the only external population-screening cohort; Chinese Mammography Database (CMMD; N = 826 four-view) and Multi-Vendor Mammography Benchmark (LUMINA; N = 468) are diagnostic cohorts, Indian Mammography DataBase (IMDB; N = 223 strict second release [r2] pathology-confirmed shown in panel; N = 1,663 exploratory) is a tertiary-oncology/diagnostic cohort with limited negative follow-up, and Mammographic Image Analysis Society (MIAS; N = 161 bilateral mediolateral oblique pairs) is a legacy digitized-film stress test. Unavailable model-cohort combinations (NYU Four-View on LUMINA and MIAS) are marked not applicable (N/A). Cohorts are not pooled.
---

## Tables

### Table 1. Dataset and Cohort Characteristics

| Dataset (Period) | Setting & Reference Standard | Images | Exams / Pairs | Cancer+ | Non-Cancer | Linkage / Cluster Units | Screening Dismissal Valid? |
|---|---|---:|---:|---:|---:|---|---|
| **RSNA** (USA 2013–20; AU 2013–15) | Organized screening; 1-y biopsy | 54,706 | 11,913 (cal: 2,382) | 486 (cal: 97) | 11,427 (cal: 2,285) | 11,913 patients | No (source only) |
| **NLBS Full** (Canada; pub 2025, redacted) | Provincial screening; path + workup/FU | 26,988 | 6,359 StudyUIDs | 151 | 6,208 | 5,942 clusters (149 pos) | View-agnostic sensitivity |
| **NLBS 4-View** (Canada; pub 2025, redacted) | Screening (4,557 norm; 1,476 FP recall) | 26,157 assoc / 24,736 canon | 6,184 | 151 | 6,033 | 5,868 clusters (149 pos) | **Yes (ONLY primary)** |
| **CMMD** (China; Jul 2012–Jan 2016) | Biopsy diagnostic; 100% path | 5,202 | 1,775 / 826 | 1,310 / 765 | 465 / 61 | 1,775 / 826 cases | No (stress test) |
| **LUMINA** (Turkey; pub 2026) | Multi-vendor diag; 100% path | 1,285 (of 1,824) | 468 | 218 | 250 | 468 cases | No (stress test) |
| **IMDB 4-View** (India; rel 2026, r1 2020) | Tertiary oncology; A path, B mixed* | 6,660 (of 12,674) | 1,665 (r1 304; r2 1,361)* | 252 (+1 ambig) | 1,411 (32 path; 1,379 no FU; +1) | 582 suffix overlaps (unverified) | No (stress test) |
| **MIAS v1.21** (UK; 1994) | Digitized film; historical labels | 322 | 161 MLO pairs | 52 | 109 (56 benign; 53 norm) | 161 pairs | No (stress test) |

*Note.—*NLBS = NL-Breast-Screening (Newfoundland and Labrador Breast Screening; 26,988 images across 5,997 folders, 6,430 subdirectories; 71 shared StudyInstanceUIDs merged; 6,181/6,184 [99.95%] GE Medical Systems, 3/6,184 Siemens; sex unrecorded); RSNA = Radiological Society of North America; CMMD = Chinese Mammography Database; LUMINA = Multi-Vendor Mammography Benchmark; IMDB = Indian Mammography DataBase (r1 = release 1, r2 = release 2); MIAS = Mammographic Image Analysis Society; AU = Australia; USA = United States of America; UK = United Kingdom; assoc = associated; cal = validation-calibration; canon = canonical; diag = diagnostic; norm = normal; path = pathology; pos = cancer-positive; pub = published; rel = released; ambig = ambiguous; FP = false-positive; FU = follow-up; MLO = mediolateral oblique; StudyUIDs = study instance unique identifiers. RSNA age: mean 58.6 ± 9.9 y (26–89; n = 11,905). NLBS 4-view age: mean 59.8 ± 7.0 y (45–83; n = 6,030). \*IMDB Analysis A (N = 284: 61 r1 + 223 r2) uses pathology only; B (N = 1,663) drops two ambiguous cases.

### Table 2. Model Configurations and Evaluation Protocols

| Model ID | Model Family | Pretraining | RSNA Training / Calibration | Input Spec & Aggregation | Experiment Group |
|---|---|---|---|---|---|
| ce_b5 | Mammo-CLIP EffNet-B5 | UPMC Mammo-CLIP | Frozen encoder; head ep 20 (BCE); cal yes | 1520x912; exam max | Primary (Stratum A) + Exp 3 |
| trust_b5 | Mammo-CLIP EffNet-B5 | UPMC Mammo-CLIP | Frozen encoder; head ep 20 (BCE+Focal+Dis); cal yes | 1520x912; exam max | Primary (Stratum A) + Exp 3 |
| dinov2_rsna | DINOv2 ViT-S/14 | LVD-142M (frozen) | Linear head (BCE); cal yes | 518x518; exam max | Primary (Stratum A) + Exp 3 |
| resnet50_rsna | ResNet-50 | ImageNet-1K | Full fine-tune (BCE); cal yes | 854x512; exam max | Primary (Stratum A) + Exp 3 |
| gmic_pretrained | GMIC (ResNet-18) | NYU (229,426) | None; primary cal yes (Cat C Exp 2) | 2944x1920; exam max | Primary (Stratum B) + Exp 2 |
| nyu_fourview_pretrained | NYU Four-View CNN | NYU (229,426) | None; primary cal yes (Cat C Exp 2) | 2677x1942 / 2974x1748; max(L,R) | Primary (Stratum B) + Exp 2 |
| gmic_rsna_finetuned | GMIC (ResNet-18) | NYU (229,426) | Partial fine-tune; cal yes | 2944x1920; exam max | Exp 1 + Exp 3 |
| nyu_fourview_rsna_finetuned | NYU Four-View CNN | NYU (229,426) | Head fine-tune; cal yes | 2677x1942 / 2974x1748; max(L,R) | Exp 1 + Exp 3 |
| glam_pretrained | NYU GLAM | NYU (2010–2017) | None; no cal (Cat C) | 2944x1920 (uint16 + z-score); exam max | Exp 2 |
| end2end_cbis_ddsm | Shen End2End RN50 | CBIS-DDSM (film) | None; no cal (Cat C) | 1152x896; exam max | Exp 2 |

*Note.—*AUROC = area under the receiver operating characteristic curve; AUPRC = area under the precision-recall curve; BCE = binary cross-entropy; Cat C = Category C (AUROC/AUPRC only); CBIS-DDSM = Curated Breast Imaging Subset of Digital Database for Screening Mammography; CNN = convolutional neural network; cal = RSNA validation-calibration threshold applied; Dis = dynamic dismissal loss; DINOv2 ViT-S/14 = self-supervised vision transformer (small, patch 14); EffNet = EfficientNet; ep 20 = fixed epoch 20 without train_calib early stopping; Exp = Experiment; GLAM = Global-Local Activation Maps; GMIC = Globally-Aware Multiple Instance Classifier; L/R = left/right breast; LVD-142M = curated DINOv2 pretraining dataset; Mammo-CLIP = Mammography Contrastive Language-Image Pretraining; NLBS = NL-Breast-Screening (Newfoundland and Labrador Breast Screening); NYU = New York University; RN50 = ResNet-50; RSNA = Radiological Society of North America; uint16 = 16-bit unsigned integer; UPMC = University of Pittsburgh Medical Center. View-agnostic models scored 26,157 associated NLBS images; NYU Four-View scored 24,736 canonical four-view inputs with 10 test-time augmentations.

### Table 3. Primary NLBS Four-View Six-Model Results at Frozen RSNA 98% Thresholds (N = 6,184; 151 Cancers)

| Model | AUROC (95% CI) | AUPRC (95% CI) | TP / FN / TN / FP | Exam Sens, % (Cluster Bootstrap 95% CI) | Cluster Sens (149), % | Spec, % (95% CI) | Dismissal, % (95% CI) | Exam CP99 / Clust Miss UB, % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ce_b5 | 0.7089 (0.6668, 0.7463) | 0.0548 (0.0418, 0.0764) | 136 / 15 / 1,870 / 4,163 | 90.07 (85.00, 94.33) | 89.93 (134/149) | 31.00 (29.75, 32.17) | 30.48 (29.26, 31.65) | 1.41 / 17.24 |
| trust_b5 | 0.7040 (0.6617, 0.7423) | 0.0539 (0.0409, 0.0747) | 128 / 23 / 2,424 / 3,609 | 84.77 (78.72, 90.23) | 84.56 (126/149) | 40.18 (38.91, 41.48) | 39.57 (38.31, 40.83) | 1.50 / 23.57 |
| dinov2_rsna | 0.6299 (0.5861, 0.6710) | 0.0425 (0.0320, 0.0628) | 148 / 3 / 595 / 5,438 | 98.01 (95.45, 100.00) | 97.99 (146/149) | 9.86 (9.09, 10.61) | 9.67 (8.91, 10.40) | 1.67 / 6.58 |
| resnet50_rsna | 0.6452 (0.5935, 0.6941) | 0.1039 (0.0656, 0.1597) | 147 / 4 / 327 / 5,706 | 97.35 (94.48, 99.38) | 97.32 (145/149) | 5.42 (4.83, 6.01) | 5.35 (4.77, 5.95) | 3.47 / 7.59 |
| gmic_pretrained | 0.8541 (0.8187, 0.8874) | 0.3437 (0.2660, 0.4240) | 147 / 4 / 1,497 / 4,536 | 97.35 (94.44, 99.39) | 97.32 (145/149) | 24.81 (23.65, 25.93) | 24.27 (23.13, 25.38) | 0.77 / 7.59 |
| nyu_fourview_pretrained | 0.7925 (0.7551, 0.8280) | 0.1490 (0.1066, 0.2118) | 151 / 0 / 120 / 5,913 | 100.00 (100.00, 100.00; degen) | 100.00 (149/149) | 1.99 (1.64, 2.37) | 1.94 (1.59, 2.31) | 3.76 / 3.04 |

*Note.—*Displayed intervals are 2,000-replicate cluster bootstrap 95% confidence intervals (CIs) over split_cluster_id (5,868 clusters), conditional on frozen Radiological Society of North America (RSNA) thresholds; zero missed cancers yielded a degenerate bootstrap sensitivity interval for nyu_fourview_pretrained (degen = degenerate zero within-sample variance). Separate exact examination-level Clopper-Pearson 95% CIs (assuming independent examinations): ce_b5 (84.15, 94.33), trust_b5 (78.03, 90.09), dinov2_rsna (94.30, 99.59), resnet50_rsna (93.36, 99.27), gmic_pretrained (93.36, 99.27), nyu_fourview_pretrained (97.59, 100.00). Clust Sens = positive-cluster sensitivity (all positive exams in positive cluster retained; N = 149; New York University [NYU] exact binomial 95% CI: 97.55, 100.00). Exam CP99 UB = 1-sided 99% Clopper-Pearson binomial upper bound on false omission rate (FN/[TN+FN], assuming independent dismissed exams); Clust Miss UB = 1-sided 99% exact binomial upper bound on positive clusters with >=1 missed cancer (N = 149). AUROC = area under the receiver operating characteristic curve; AUPRC = area under the precision-recall curve; TP = true positive; FN = false negative; TN = true negative; FP = false positive; NLBS = NL-Breast-Screening (Newfoundland and Labrador Breast Screening); Sens = sensitivity; Spec = specificity (TN/6,033); Dismissal = (TN+FN)/6,184.

### Table 4. Training-Regime, Cluster-Aware Paired Contrasts, and Pretrained Strategy Analyses on NLBS (N = 6,184)

| Panel & Comparison | AUROC / ΔAUROC (95% CI) | Sens / ΔSens, pp (95% CI) | Sens Clust P (Holm)* | Spec / ΔSpec, pp (95% CI) | Dis / ΔDis, pp (95% CI) | Dis Z Holm P† |
|---|---|---|---|---|---|---|
| **Panel A: Within-Architecture RSNA Fine-Tuning (Exp 1)** | | | | | | |
| gmic_pretrained vs gmic_rsna_finetuned | 0.8541 vs 0.8624 | 97.35 (147/151) vs 96.03 (145/151) | — | 24.81 (1,497/6,033) vs 33.88 (2,044/6,033) | 24.27 (1,501/6,184) vs 33.15 (2,050/6,184) | — |
| nyu_fourview_pretrained vs nyu_fourview_rsna_finetuned | 0.7925 vs 0.7846 | 100.00 (151/151) vs 96.69 (146/151) | — | 1.99 (120/6,033) vs 14.97 (903/6,033) | 1.94 (120/6,184) vs 14.68 (908/6,184) | — |
| **Panel B: Cluster-Aware Paired Contrasts (Frozen 98%)** | | | | | | |
| ce_b5 minus trust_b5 (shared backbone) | +0.0049 (+0.0005, +0.0090) | +5.30 (+1.90, +9.15) | 0.0078 (0.074) | -9.18 (-9.91, -8.48) | -9.09 (-9.79, -8.40) | 2.02 x 10^-120 |
| gmic_pretrained minus ce_b5 | +0.1452 (+0.1014, +0.1866) | +7.28 (+2.61, +12.27) | 0.0074 (0.074) | -6.18 (-7.53, -4.82) | -6.21 (-7.54, -4.86) | 6.14 x 10^-19 |
| gmic_pretrained minus nyu_fourview_pretrained | +0.0617 (+0.0264, +0.0971) | -2.65 (-5.56, -0.61) | 0.125 (0.75) | +22.82 (+21.66, +23.94) | +22.33 (+21.20, +23.43) | 1.05 x 10^-258 |
| **Panel C: Threshold-Independent Pretrained (Exp 2, Cat C)** | | | | | | |
| gmic_pretrained minus glam_pretrained | +0.0535 (+0.0257, +0.0801) | N/A | N/A | N/A | N/A | N/A |
| gmic_pretrained minus end2end_cbis_ddsm | +0.3249 (+0.2653, +0.3823) | N/A | N/A | N/A | N/A | N/A |
| glam_pretrained minus end2end_cbis_ddsm | +0.2714 (+0.2146, +0.3291) | N/A | N/A | N/A | N/A | N/A |
| nyu_fourview_pretrained minus end2end_cbis_ddsm | +0.2633 (+0.2077, +0.3200) | N/A | N/A | N/A | N/A | N/A |

*Note.—*AUROC = area under the receiver operating characteristic curve; CI = confidence interval; Clust = cluster-level; Exp = Experiment; GMIC = Globally-Aware Multiple Instance Classifier; NLBS = NL-Breast-Screening (Newfoundland and Labrador Breast Screening); NYU = New York University; RSNA = Radiological Society of North America; Sens = sensitivity; Spec = specificity; Dis = overall dismissal; pp = percentage points; Cat C = Category C; N/A = not applicable (thresholdless discrimination only). Panel B shows exact observed differences with unadjusted shared cluster-bootstrap 95% CIs (2,000 replicates, seed 42, 5,868 clusters). \*Cluster-level sign-flip permutation across 149 positive clusters (assuming independent clusters and within-cluster sign symmetry under H0), Holm adjusted across 15 pairs. †Obuchowski-family cluster-adjusted Z test (DEFF = intra-cluster design effect, 1.016–1.124) with log-domain Holm across 15 pairs; unadjusted 50,000-permutation cross-check P <= 0.00002. Cross-model missed-cancer overlap (151 cancers): 121/151 retained by all six primary models, 30/151 missed by at least one, ce_b5/trust_b5 Jaccard = 0.652, and dinov2_rsna 3 disjoint misses (Jaccard = 0.000).