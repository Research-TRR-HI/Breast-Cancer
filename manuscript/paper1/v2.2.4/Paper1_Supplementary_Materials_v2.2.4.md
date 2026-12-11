# Paper 1 — Supplementary Materials (v2.2.4)

**Manuscript Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort  
**Governing Research Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Supplementary Methods & Provenance

### S1. Cohort Linkage, Reference Standards, Preprocessing, and Model Provenance
All public DICOM archives underwent modality- and Value-of-Interest (VOI) lookup-table decoding (`pydicom`) with `MONOCHROME1` photometric inversion so high pixel intensity uniformly represents dense fibroglandular tissue. MIAS 8-bit digitized screen-film images (stored with chest wall at top) were rotated 90 degrees upright (left counter-clockwise, right clockwise) and rescaled to uint16.

- **Post-Hoc Model Expansion Timeline:** Initial NLBS evaluation (CE-only and independent TRUST-style RSNA models) occurred on November 20, 2026; four additional primary models (`dinov2_rsna`, `resnet50_rsna`, `gmic_pretrained`, `nyu_fourview_pretrained`) were added on November 24, 2026; Experiments 1–3 followed post hoc. Target outcomes never entered training, fine-tuning, checkpoint selection, or threshold estimation, and all model predictions and dismissal flags were frozen and SHA-256 locked prior to joining external reference standards.
- **RSNA-Trained Preprocessing Pipeline (`ce_b5`, `trust_b5`, `dinov2_rsna`, `resnet50_rsna`):** Right-breast images (`ImageLaterality == R`) were horizontally mirrored; breast foreground masks were segmented via border-median thresholding, hole filling, and 9x9 morphological closing, cropped with a 10% margin, and quantized to lossless uint16 (`1520x912` bilinear resize; `0` NLBS crop fallbacks). `ce_b5` and `trust_b5` normalized per-image to `[0, 1]` and standardized (`mean 0.3089279`, `std 0.25053555`); `dinov2_rsna` padded square and resized to `518x518` with ImageNet normalization; `resnet50_rsna` resized to `854x512` with ImageNet normalization. View-agnostic models scored all associated DICOM images (`26,157` in primary NLBS four-view; `26,988` full NLBS) and aggregated by examination maximum.
- **NYU and GMIC Pipelines:** Border-median background subtraction, uint16 rescaling, chest-wall alignment (`fliplr`), optimal-center cropping (`2944x1920` GMIC; `2677x1942` craniocaudal and `2974x1748` mediolateral oblique NYU Four-View), and per-image z-score standardization. RSNA fine-tuned checkpoints (`gmic_rsna_finetuned` epoch 1, `train_calib` AUROC `0.8733`; `nyu_fourview_rsna_finetuned` epoch 5, AUROC `0.8056`; `dinov2_rsna` epoch 2; `resnet50_rsna` epoch 2) were selected strictly on RSNA `train_calib`. NYU Four-View evaluated `24,736` canonical four-view images (`4 x 6,184`) with 10 test-time augmentations (`seed 0`) and `max(L, R)` scoring.
- **Frozen Empirical Threshold Calibration:** On RSNA `val_calib` (`2,382` patients; `C = 97` cancers), thresholds targeting recall `r` (`0.98`, `0.95`) selected the 0-based sorted positive score index `k = C - ceil(r * C)` (`k = 1` for `98%`, i.e., the second lowest positive score, retaining `96/97 = 98.97%`), guaranteeing ties at `score >= tau` are retained and `score < tau` proposed for dismissal. All primary counts use deterministic CPU FP32 thresholds (`0.096193` for `ce_b5` and `0.179548` for `trust_b5`; Stage B AMP FP16 values `0.096191` / `0.179565` yield identical confusion matrices).

| Model ID | Backbone / Source | Training & Selection | Checkpoint Hash (First 16 Hex) | RSNA tau_98 | RSNA tau_95 |
|---|---|---|---|---:|---:|
| ce_b5 | Mammo-CLIP EffNet-B5 | UPMC (frozen) + head train 20 ep BCE (lr 3e-5, fixed ep 20) | adf1443455ee1b50 | 0.096193 | 0.124415 |
| trust_b5 | Mammo-CLIP EffNet-B5 | UPMC (frozen) + head train 20 ep BCE+Focal+Dis (m=0.10, lr 3e-5, fixed ep 20) | 63388d790ce9cf8a | 0.179548 | 0.195463 |
| dinov2_rsna | DINOv2 ViT-S/14 | LVD-142M frozen + linear head (best ep 2) | b141c2631ca8e54e | 0.183436 | 0.206516 |
| resnet50_rsna | ResNet-50 | ImageNet-1K + full FT (best ep 2) | ed620c61e38ce47c | 0.000993 | 0.006931 |
| gmic_pretrained | GMIC (ResNet-18) | NYU 229,426 exams (0 RSNA) | 3b792e6de22fdccd | 0.028874 | 0.046641 |
| nyu_fourview_pretrained | NYU 4-View CNN | NYU 229,426 exams (10 TTA) | 9a1d97f93493ea20 | 0.021428 | 0.034991 |
| gmic_rsna_finetuned | GMIC Partial FT | NYU + RSNA (10.63M/14.11M, best ep 1) | 11efb7c65f773fc7 | 0.130208 | 0.158398 |
| nyu_fourview_rsna_finetuned | NYU 4-View Head FT | NYU + RSNA (533,520 params, best ep 5) | b42a8b7d623210cd | 0.047732 | 0.069086 |
| glam_pretrained | NYU GLAM | NYU 2010–2017 (2944x1920 uint16 + z-score) | a647ba9176b3e11d | Cat C only | Cat C only |
| end2end_cbis_ddsm | Shen End2End RN50 | CBIS-DDSM film (1152x896) | 1c93c4c3ff7f997c | Cat C only | Cat C only |

### S2. Cluster-Aware Statistical Audit & Uncertainty Methodology
All metrics were verified deterministically (`seed = 42`, `B = 2,000` bootstrap replicates, `R_perm = 50,000` permutations, 6/6 automated determinism/leakage checks). Conditional 95% confidence intervals (CIs) resample `5,868` `split_cluster_id` units jointly across models (`0` missed cancers produce degenerate zero-width intervals suppressed without fabrication). Exam-level Clopper-Pearson 99% upper bounds on false omission rate (`FN/[TN+FN]`) assume independent dismissed exams and are strictly separated from positive-cluster miss 99% bounds (`N = 149` clusters). Two-stage nested bootstrap resampled the `2,382` RSNA `val_calib` patients and `5,868` NLBS clusters independently without target-label leakage. Paired retention contrasts used exact within-cluster sign-flip permutation across `149` positive clusters (assuming cluster independence and within-cluster null symmetry; both two-cancer clusters were concordant across all 15 pairs). Paired dismissal contrasts used Obuchowski-family cluster-adjusted Z tests (`log10` normal survival + log-domain Holm-Bonferroni per 15-pair family at `alpha = 0.05`) checked against `50,000`-permutation unadjusted bounds (`P <= 0.00002`, floor `1/50,001`). Median shifts and KS D statistics are descriptive.

---

## Supplementary Tables

### Table S1. RSNA Source Evaluation (val_calib, N = 2,382 Patients, 97 Cancers — 2-Fold Patient-Disjoint OOF)

| Model | Source Family | AUROC (95% CI) | AUPRC (95% CI) | OOF @98% Sens (Missed) | OOF @98% Dis | OOF @95% Sens (Missed) | OOF @95% Dis |
|---|---|---|---|---|---|---|---|
| ce_b5 | RSNA-Sup | 0.7428 (0.6930, 0.7882) | 0.1064 (0.0785, 0.1504) | 98.97% (1) | 11.67% | 89.69% (10) | 29.09% |
| trust_b5 | RSNA-Sup | 0.7442 (0.6939, 0.7896) | 0.1072 (0.0794, 0.1500) | 98.97% (1) | 12.80% | 89.69% (10) | 29.43% |
| dinov2_rsna | RSNA-Sup | 0.6302 (0.5791, 0.6802) | 0.0684 (0.0482, 0.1110) | 96.91% (3) | 7.77% | 95.88% (4) | 14.11% |
| resnet50_rsna | RSNA-Sup | 0.6580 (0.6046, 0.7098) | 0.0869 (0.0609, 0.1346) | 97.94% (2) | 7.51% | 95.88% (4) | 14.02% |
| gmic_pretrained | NYU-Pretrained | 0.8301 (0.7885, 0.8710) | 0.2509 (0.1719, 0.3346) | 98.97% (1) | 13.39% | 91.75% (8) | 38.54% |
| nyu_fourview_pretrained | NYU-Pretrained | 0.7721 (0.7211, 0.8200) | 0.1924 (0.1296, 0.2813) | 96.91% (3) | 6.76% | 96.91% (3) | 14.57% |
| gmic_rsna_finetuned | RSNA-FT (Exp 1) | 0.8570 (0.8177, 0.8936) | 0.3132 (0.2193, 0.4060) | 96.91% (3) | 21.70% | 95.88% (4) | 39.50% |
| nyu_fourview_rsna_finetuned | RSNA-FT (Exp 1) | 0.8013 (0.7549, 0.8450) | 0.2362 (0.1605, 0.3322) | 98.97% (1) | 9.32% | 92.78% (7) | 32.70% |

*Note.—*RSNA = Radiological Society of North America; val_calib = validation-calibration; AUROC = area under the receiver operating characteristic curve; AUPRC = area under the precision-recall curve; CI = confidence interval; OOF = out-of-fold; Sens = sensitivity; Dis = overall dismissal; Sup = RSNA-supervised; FT = fine-tuned; Exp = Experiment; NYU = New York University. Half-fold calibration on 48–49 cancers yields 96.91%–97.94% OOF sensitivity despite >=98.97% full-val_calib retention.

### Table S2. Exact Binomial, FOR Cluster Bootstrap, Cluster-Miss UB (149), and Nested Bootstrap 95% CIs on NLBS (N = 6,184, Frozen 98%)

| Model | Exam CP95 Sens (151), % | Cluster All-Ret (149) & CP95, % | Exam FOR (FN/Dis) & Cluster 95% CI | Exam CP99 / Clust Miss UB, % | Nested tau_98 95% CI | Nested 95% CI Sens, % | Nested 95% CI Spec / Dis, % |
|---|---|---|---|---|---|---|---|
| ce_b5 | (84.15, 94.33) | 134/149 (83.94, 94.26) | 0.80% (0.43, 1.21) | 1.41 / 17.24 | (0.075850, 0.138102) | (73.51, 98.73) | (15.40, 57.24) / (15.08, 56.42) |
| trust_b5 | (78.03, 90.09) | 126/149 (77.74, 89.96) | 0.94% (0.58, 1.34) | 1.50 / 23.57 | (0.136995, 0.230669) | (64.73, 98.73) | (14.38, 66.39) / (14.09, 65.58) |
| dinov2_rsna | (94.30, 99.59) | 146/149 (94.23, 99.58) | 0.50% (0.00, 1.16) | 1.67 / 6.58 | (0.173670, 0.224307) | (90.19, 100.00) | (6.87, 24.36) / (6.72, 24.05) |
| resnet50_rsna | (93.36, 99.27) | 145/149 (93.27, 99.26) | 1.21% (0.29, 2.54) | 3.47 / 7.59 | (0.000897, 0.007065) | (82.16, 99.35) | (4.67, 21.00) / (4.60, 20.81) |
| gmic_pretrained | (93.36, 99.27) | 145/149 (93.27, 99.26) | 0.27% (0.06, 0.57) | 0.77 / 7.59 | (0.017923, 0.071638) | (89.37, 99.37) | (12.56, 53.62) / (12.28, 52.68) |
| nyu_fourview_pretrained | (97.59, 100.00) | 149/149 (97.55, 100.00) | 0.00% (Degen, FN=0) | 3.76 / 3.04 | (0.021115, 0.039805) | (96.18, 100.00) | (1.62, 22.42) / (1.59, 21.94) |

*Note.—*NLBS = NL-Breast-Screening (Newfoundland and Labrador Breast Screening); CP95/CP99 = exact 95%/99% Clopper-Pearson interval/upper bound; FOR = false omission rate (FN/[TN+FN]); Clust All-Ret = positive clusters retaining all positive exams; Miss UB = positive-cluster miss bound; Spec = specificity; Sens = sensitivity; degen = degenerate zero-variance interval.

### Table S3. NLBS Secondary Sensitivity Analyses: 95% Thresholds (N = 6,184), Full Cohort (N = 6,359), and Cluster-Collapsed (N = 5,868, 149 Pos)

| Model | @95% Sens (Missed) | @95% Spec | @95% Dis | Full (N=6,359) AUROC (95% CI) | Full @98% Sens / Dis | Cluster (N=5,868) AUROC (95% CI) | Cluster @98% Sens / Dis |
|---|---|---|---|---|---|---|---|
| ce_b5 | 80.13% (30) | 50.41% | 49.66% | 0.7101 (0.6694, 0.7469) | 90.07% / 30.62% | 0.7045 (0.6615, 0.7429) | 89.93% / 29.58% |
| trust_b5 | 80.79% (29) | 50.04% | 49.29% | 0.7052 (0.6644, 0.7429) | 84.77% / 39.77% | 0.6997 (0.6568, 0.7391) | 84.56% / 38.57% |
| dinov2_rsna | 94.04% (9) | 17.72% | 17.43% | 0.6301 (0.5856, 0.6727) | 98.01% / 9.66% | 0.6252 (0.5813, 0.6666) | 97.99% / 9.56% |
| resnet50_rsna | 84.77% (23) | 19.89% | 19.78% | 0.6452 (0.5953, 0.6948) | 97.35% / 5.38% | 0.6363 (0.5852, 0.6860) | 97.32% / 5.03% |
| gmic_pretrained | 93.38% (10) | 39.27% | 38.47% | 0.8554 (0.8205, 0.8883) | 97.35% / 24.69% | 0.8505 (0.8141, 0.8844) | 97.32% / 23.26% |
| nyu_fourview_pretrained | 99.34% (1) | 15.98% | 15.60% | Excluded (4-view) | Excluded | 0.7890 (0.7524, 0.8242) | 100.00% / 1.87% |
| gmic_rsna_finetuned | 92.05% (12) | 41.79% | 40.96% | 0.8637 (0.8299, 0.8963) | 96.03% / 33.65% | 0.8578 (0.8219, 0.8917) | 95.97% / 32.04% |
| nyu_fourview_rsna_finetuned | 91.39% (13) | 35.89% | 35.22% | Excluded (4-view) | Excluded | 0.7816 (0.7385, 0.8236) | 96.64% / 14.26% |

*Note.—*NLBS = NL-Breast-Screening; RSNA = Radiological Society of North America; AUROC = area under the receiver operating characteristic curve; CI = confidence interval; Sens/Spec/Dis = sensitivity/specificity/dismissal; Pos = positive. Exp 1 clusters (N = 149): gmic_rsna_finetuned 143/149 (95.97%; 95% Clopper-Pearson CI [CP95]: 91.44%, 98.51%; 99% upper bound [CP99 UB] 9.50%); nyu_fourview_rsna_finetuned 144/149 (96.64%; CP95: 92.34%, 98.90%; CP99 UB 8.56%).

### Table S4. Experiment 2 — Original Pretrained Models (Category C Threshold-Independent Evaluation on NLBS)

| Model ID | 4-View (N=6,184) AUROC (95% CI) | 4-View AUPRC (95% CI) | Full Cohort (N=6,359) AUROC | Cluster-Collapsed (N=5,868) AUROC |
|---|---|---|---|---|
| gmic_pretrained | 0.8541 (0.8187, 0.8874) | 0.3437 (0.2660, 0.4240) | 0.8554 (0.8205, 0.8883) | 0.8505 (0.8141, 0.8844) |
| glam_pretrained | 0.8006 (0.7613, 0.8371) | 0.1163 (0.0891, 0.1608) | 0.8019 (0.7635, 0.8383) | 0.7953 (0.7556, 0.8325) |
| nyu_fourview_pretrained | 0.7925 (0.7551, 0.8280) | 0.1490 (0.1066, 0.2118) | Excluded (4-view) | 0.7890 (0.7524, 0.8242) |
| end2end_cbis_ddsm | 0.5292 (0.4796, 0.5783) | 0.0446 (0.0295, 0.0777) | 0.5286 (0.4782, 0.5777) | 0.5312 (0.4826, 0.5792) |

*Pairwise Category C ΔAUROC (95% bootstrap CIs):* gmic - glam = +0.0535 (+0.0257, +0.0801); gmic - nyu = +0.0617 (+0.0264, +0.0971); nyu - glam = -0.0082 (-0.0386, +0.0229); gmic - end2end = +0.3249 (+0.2653, +0.3823); glam - end2end = +0.2714 (+0.2146, +0.3291); nyu - end2end = +0.2633 (+0.2077, +0.3200).

*Note.—*AUROC/AUPRC = area under the receiver operating characteristic / precision-recall curve; CI = confidence interval; NLBS = NL-Breast-Screening; NYU = New York University.

### Table S5. Experiment 3 — CMMD (China) & LUMINA (Turkey) Diagnostic Stress Tests

| Cohort | Model | AUROC (95% CI) | AUPRC (95% CI) | @98% Sens (Missed) | @98% Below-Thr | @95% Sens (Missed) |
|---|---|---|---|---|---|---|
| **CMMD 4-View** (N=826, 765 pos) | ce_b5 | 0.6414 (0.5768, 0.7065) | 0.9583 (0.9430, 0.9719) | 48.76% (392) | 52.78% | 35.29% (495) |
| **CMMD 4-View** | trust_b5 | 0.6474 (0.5832, 0.7121) | 0.9588 (0.9437, 0.9724) | 45.36% (418) | 56.42% | 38.43% (471) |
| **CMMD 4-View** | dinov2_rsna | 0.6567 (0.5810, 0.7285) | 0.9558 (0.9376, 0.9711) | 70.98% (222) | 30.75% | 59.08% (313) |
| **CMMD 4-View** | resnet50_rsna | 0.4741 (0.4071, 0.5392) | 0.9303 (0.9074, 0.9511) | 99.35% (5) | 0.61% | 95.29% (36) |
| **CMMD 4-View** | gmic_rsna_finetuned | 0.7059 (0.6520, 0.7574) | 0.9699 (0.9580, 0.9796) | 96.86% (24) | 3.51% | 93.07% (53) |
| **CMMD 4-View** | nyu_fourview_rsna_finetuned | 0.7137 (0.6559, 0.7699) | 0.9674 (0.9505, 0.9801) | 92.94% (54) | 7.51% | 81.57% (141) |
| **CMMD Full** (N=1,775, 1,310 pos) | ce_b5 | 0.6631 (0.6354, 0.6909) | 0.8484 (0.8277, 0.8696) | 44.58% (726) | 61.63% | 32.60% (883) |
| **CMMD Full** | trust_b5 | 0.6654 (0.6375, 0.6928) | 0.8494 (0.8286, 0.8705) | 41.53% (766) | 64.56% | 35.11% (850) |
| **CMMD Full** | dinov2_rsna | 0.6794 (0.6515, 0.7083) | 0.8460 (0.8234, 0.8673) | 64.66% (463) | 42.42% | 53.36% (611) |
| **CMMD Full** | resnet50_rsna | 0.5776 (0.5482, 0.6055) | 0.8002 (0.7752, 0.8242) | 98.93% (14) | 1.01% | 93.13% (90) |
| **CMMD Full** | gmic_rsna_finetuned | 0.7671 (0.7450, 0.7894) | 0.9075 (0.8929, 0.9211) | 94.81% (68) | 8.96% | 91.15% (116) |
| **LUMINA Full** (N=468, 218 pos) | ce_b5 | 0.6693 (0.6186, 0.7206) | 0.6654 (0.6017, 0.7345) | 95.87% (9) | 2.35% | 93.12% (15) |
| **LUMINA Full** | trust_b5 | 0.6708 (0.6201, 0.7230) | 0.6688 (0.6052, 0.7366) | 94.04% (13) | 3.42% | 93.12% (15) |
| **LUMINA Full** | dinov2_rsna | 0.5730 (0.5216, 0.6241) | 0.5879 (0.5184, 0.6606) | 92.20% (17) | 6.62% | 86.70% (29) |
| **LUMINA Full** | resnet50_rsna | 0.5753 (0.5209, 0.6274) | 0.5713 (0.5035, 0.6410) | 89.91% (22) | 10.68% | 77.52% (49) |
| **LUMINA Full** | gmic_rsna_finetuned | 0.7426 (0.6943, 0.7879) | 0.7800 (0.7283, 0.8279) | 93.58% (14) | 5.34% | 91.74% (18) |

*Note.—*CMMD = Chinese Mammography Database; LUMINA = Multi-Vendor Mammography Benchmark; AUROC/AUPRC = area under the ROC/precision-recall curve; CI = confidence interval; Sens = sensitivity; Below-Thr = below threshold (overall dismissal).

### Table S6. Experiment 3 Expansion — IMDB India (4-View FFDM: r1, r2, Combined) & MIAS UK (Legacy Film)

| Cohort & Subset | Model | AUROC | AUPRC | @98% TP/TN/FP/FN | @98% Sens | @98% Spec | @95% Sens (Missed) |
|---|---|---|---|---|---|---|---:|
| **IMDB A (r1, N=61, 60 pos)** | ce_b5 / trust_b5 | 0.5000 / 0.5167 | 0.9888 / 0.9894 | 60/0/1/0 / 60/0/1/0 | 100.00% / 100.00% | 0.00% / 0.00% | 100.00% (0) / 100.00% (0) |
| **IMDB A (r1, N=61)** | dinov2 / resnet50 | 0.4000 / 0.4167 | 0.9853 / 0.9860 | 60/0/1/0 / 59/0/1/1 | 100.00% / 98.33% | 0.00% / 0.00% | 100.00% (0) / 91.67% (5) |
| **IMDB A (r1, N=61)** | gmic_ft / nyu_ft | 0.2000 / 0.4667 | 0.9747 / 0.9878 | 59/0/1/1 / 60/0/1/0 | 98.33% / 100.00% | 0.00% / 0.00% | 96.67% (2) / 96.67% (2) |
| **IMDB A (r2, N=223, 192 pos)** | ce_b5 / trust_b5 | 0.5061 / 0.5040 | 0.8649 / 0.8634 | 175/3/28/17 / 170/3/28/22 | 91.15% / 88.54% | 9.68% / 9.68% | 83.85% (31) / 85.42% (28) |
| **IMDB A (r2, N=223)** | dinov2 / resnet50 | 0.5204 / 0.5632 | 0.8822 / 0.8817 | 190/0/31/2 / 189/0/31/3 | 98.96% / 98.44% | 0.00% / 0.00% | 98.96% (2) / 89.58% (20) |
| **IMDB A (r2, N=223)** | gmic_ft / nyu_ft | 0.5109 / 0.5576 | 0.8824 / 0.8909 | 185/0/31/7 / 191/0/31/1 | 96.35% / 99.48% | 0.00% / 0.00% | 91.67% (16) / 94.27% (11) |
| **IMDB A (r1+r2, N=284, 252 pos)** | ce_b5 / trust_b5 | 0.5510 / 0.5515 | 0.9038 / 0.9034 | 235/3/29/17 / 230/3/29/22 | 93.25% / 91.27% | 9.38% / 9.38% | 87.70% (31) / 88.89% (28) |
| **IMDB A (r1+r2, N=284)** | dinov2 / resnet50 | 0.5213 / 0.5442 | 0.9066 / 0.9017 | 250/0/32/2 / 248/0/32/4 | 99.21% / 98.41% | 0.00% / 0.00% | 99.21% (2) / 90.08% (25) |
| **IMDB A (r1+r2, N=284)** | gmic_ft / nyu_ft | 0.5035 / 0.5501 | 0.9033 / 0.9094 | 244/0/32/8 / 251/0/32/1 | 96.83% / 99.60% | 0.00% / 0.00% | 92.86% (18) / 94.84% (13) |
| **IMDB B (r1, N=304)** | ce_b5 / trust_b5 | 0.5212 / 0.5082 | 0.2398 / 0.2323 | 60/0/244/0 / 60/0/244/0 | 100.00% / 100.00% | 0.00% / 0.00% | 100.00% (0) / 100.00% (0) |
| **IMDB B (r1, N=304)** | dinov2 / resnet50 | 0.5055 / 0.4971 | 0.2627 / 0.2449 | 60/0/244/0 / 59/4/240/1 | 100.00% / 98.33% | 0.00% / 1.64% | 100.00% (0) / 91.67% (5) |
| **IMDB B (r1, N=304)** | gmic_ft / nyu_ft | 0.5169 / 0.5476 | 0.2511 / 0.2410 | 59/3/241/1 / 60/2/242/0 | 98.33% / 100.00% | 1.23% / 0.82% | 96.67% (2) / 96.67% (2) |
| **IMDB B (r2, N=1,359)** | ce_b5 / trust_b5 | 0.5379 / 0.5365 | 0.1591 / 0.1589 | 175/168/999/17 / 170/207/960/22 | 91.15% / 88.54% | 14.40% / 17.74% | 83.85% (31) / 85.42% (28) |
| **IMDB B (r2, N=1,359)** | dinov2 / resnet50 | 0.5103 / 0.5299 | 0.1529 / 0.1630 | 190/5/1162/2 / 189/14/1153/3 | 98.96% / 98.44% | 0.43% / 1.20% | 98.96% (2) / 89.58% (20) |
| **IMDB B (r2, N=1,359)** | gmic_ft / nyu_ft | 0.5170 / 0.5115 | 0.1539 / 0.1573 | 185/57/1110/7 / 191/10/1157/1 | 96.35% / 99.48% | 4.88% / 0.86% | 91.67% (16) / 94.27% (11) |
| **IMDB B (r1+r2, N=1,663)** | ce_b5 / trust_b5 | 0.5444 / 0.5421 | 0.1779 / 0.1773 | 235/168/1243/17 / 230/207/1204/22 | 93.25% / 91.27% | 11.91% / 14.67% | 87.70% (31) / 88.89% (28) |
| **IMDB B (r1+r2, N=1,663)** | dinov2 / resnet50 | 0.5102 / 0.5182 | 0.1660 / 0.1760 | 250/5/1406/2 / 248/18/1393/4 | 99.21% / 98.41% | 0.35% / 1.28% | 99.21% (2) / 90.08% (25) |
| **IMDB B (r1+r2, N=1,663)** | gmic_ft / nyu_ft | 0.5180 / 0.5154 | 0.1694 / 0.1661 | 244/60/1351/8 / 251/12/1399/1 | 96.83% / 99.60% | 4.25% / 0.85% | 92.86% (18) / 94.84% (13) |
| **MIAS (N=161, 52 pos)** | ce_b5 / trust_b5 | 0.5258 / 0.5319 | 0.3426 / 0.3419 | 49/13/96/3 / 45/26/83/7 | 94.23% / 86.54% | 11.93% / 23.85% | 86.54% (7) / 86.54% (7) |
| **MIAS (N=161, 52 pos)** | dinov2 / resnet50 | 0.5567 / 0.4486 | 0.3981 / 0.3064 | 4/101/8/48 / 34/33/76/18 | 7.69% / 65.38% | 92.66% / 30.28% | 5.77% (49) / 28.85% (37) |
| **MIAS (N=161, 52 pos)** | gmic_ft / nyu_ft | 0.5453 / Excluded | 0.3965 / Excluded | 8/102/7/44 / Excluded | 15.38% / Excluded | 93.58% / Excluded | 13.46% (45) / Excluded |

*Note.—*IMDB = Indian Mammography DataBase (r1/r2 = releases 1/2); MIAS = Mammographic Image Analysis Society; FFDM = full-field digital mammography; AUROC/AUPRC = area under the ROC/precision-recall curve; TP/TN/FP/FN = true positive/true negative/false positive/false negative; Sens/Spec = sensitivity/specificity; ft = fine-tuned.

### Table S7. Complete 15-Pair NLBS Cluster-Aware Contrasts & Log-Domain Holm-Adjusted P Values (N = 6,184; 5,868 Clusters)

| Contrast (A minus B) | ΔAUROC (95% CI) | ΔSens, pp (95% CI) | Sens Clust P (Holm) | ΔSpec, pp (95% CI) | ΔDis, pp (95% CI) | Dis Clust Z (DEFF) | Dis Z Holm P [log10 P] (Unadj Perm) |
|---|---|---|---|---|---|---:|---:|
| ce_b5 - trust_b5 | +0.0049 (+0.0005, +0.0090) | +5.30 (+1.90, +9.15) | 0.00781 (0.0739) | -9.18 (-9.91, -8.48) | -9.09 (-9.79, -8.40) | -23.42 (1.021) | 2.02e-120 [-119.69] (<= 0.00002) |
| ce_b5 - dinov2_rsna | +0.0789 (+0.0275, +0.1299) | -7.95 (-13.33, -2.72) | 0.00754 (0.0739) | +21.13 (+19.66, +22.52) | +20.81 (+19.36, +22.20) | +27.04 (1.111) | 3.76e-160 [-159.42] (<= 0.00002) |
| ce_b5 - resnet50_rsna | +0.0637 (+0.0079, +0.1191) | -7.28 (-12.26, -2.16) | 0.01273 (0.0891) | +25.58 (+24.27, +26.84) | +25.13 (+23.84, +26.37) | +34.11 (1.101) | 5.91e-254 [-253.23] (<= 0.00002) |
| ce_b5 - gmic_pretrained | -0.1452 (-0.1866, -0.1014) | -7.28 (-12.27, -2.61) | 0.00739 (0.0739) | +6.18 (+4.82, +7.53) | +6.21 (+4.86, +7.54) | +8.89 (1.016) | 6.14e-19 [-18.21] (<= 0.00002) |
| ce_b5 - nyu_fourview_pretrained | -0.0836 (-0.1276, -0.0418) | -9.93 (-15.00, -5.67) | 6.10e-05 (0.00079) | +29.01 (+27.74, +30.17) | +28.54 (+27.31, +29.72) | +39.07 (1.120) | <1e-300 [-332.01] (<= 0.00002) |
| trust_b5 - dinov2_rsna | +0.0741 (+0.0232, +0.1265) | -13.25 (-20.00, -6.96) | 8.80e-05 (0.00106) | +30.32 (+28.80, +31.87) | +29.90 (+28.38, +31.39) | +34.86 (1.116) | 3.36e-265 [-264.47] (<= 0.00002) |
| trust_b5 - resnet50_rsna | +0.0588 (+0.0016, +0.1140) | -12.58 (-18.98, -6.62) | 0.00016 (0.00172) | +34.76 (+33.38, +36.12) | +34.22 (+32.85, +35.57) | +41.06 (1.109) | <1e-300 [-366.63] (<= 0.00002) |
| trust_b5 - gmic_pretrained | -0.1501 (-0.1916, -0.1065) | -12.58 (-18.44, -7.09) | 2.10e-05 (0.00029) | +15.37 (+13.96, +16.75) | +15.30 (+13.90, +16.65) | +20.66 (1.021) | 4.47e-94 [-93.35] (<= 0.00002) |
| trust_b5 - nyu_fourview_pretrained | -0.0885 (-0.1334, -0.0460) | -15.23 (-21.28, -9.77) | 2.38e-07 (3.58e-06) | +38.19 (+36.90, +39.50) | +37.63 (+36.36, +38.90) | +45.16 (1.124) | <1e-300 [-443.45] (<= 0.00002) |
| dinov2_rsna - resnet50_rsna | -0.0153 (-0.0735, +0.0431) | +0.66 (-2.74, +3.97) | 1.00 (1.00) | +4.44 (+3.50, +5.35) | +4.32 (+3.38, +5.20) | +9.08 (1.043) | 2.21e-19 [-18.66] (<= 0.00002) |
| dinov2_rsna - gmic_pretrained | -0.2242 (-0.2812, -0.1706) | +0.66 (-3.11, +4.23) | 1.00 (1.00) | -14.95 (-16.41, -13.55) | -14.60 (-16.02, -13.19) | -20.16 (1.100) | 1.18e-89 [-88.93] (<= 0.00002) |
| dinov2_rsna - nyu_fourview_pretrained | -0.1625 (-0.2181, -0.1128) | -1.99 (-4.55, +0.00) | 0.25 (1.00) | +7.87 (+7.05, +8.70) | +7.73 (+6.91, +8.53) | +17.89 (1.053) | 5.78e-71 [-70.24] (<= 0.00002) |
| resnet50_rsna - gmic_pretrained | -0.2089 (-0.2670, -0.1500) | +0.00 (-3.80, +3.57) | 1.00 (1.00) | -19.39 (-20.63, -18.16) | -18.92 (-20.14, -17.71) | -28.06 (1.092) | 2.38e-172 [-171.62] (<= 0.00002) |
| resnet50_rsna - nyu_fourview_pretrained | -0.1472 (-0.2115, -0.0844) | -2.65 (-5.52, -0.62) | 0.125 (0.75) | +3.43 (+2.70, +4.11) | +3.41 (+2.70, +4.09) | +9.89 (1.032) | 1.36e-22 [-21.87] (<= 0.00002) |
| gmic_pretrained - nyu_fourview_pretrained | +0.0617 (+0.0264, +0.0971) | -2.65 (-5.56, -0.61) | 0.125 (0.75) | +22.82 (+21.66, +23.94) | +22.33 (+21.20, +23.43) | +34.43 (1.112) | 1.05e-258 [-257.98] (<= 0.00002) |

*Note.—*NLBS = NL-Breast-Screening; AUROC = area under the receiver operating characteristic curve; CI = confidence interval; Sens/Spec/Dis = sensitivity/specificity/dismissal; pp = percentage points; Clust = cluster sign-flip permutation; DEFF = design effect; Unadj Perm = unadjusted 50,000-permutation check (floor 0.00002). Holm applies per 15-pair family (`alpha = 0.05`) in log10 domain.

### Table S8. Completed Comparisons Versus Incomplete Component Ablations

| Category | Status | Scope |
|---|---|---|
| **Completed Comparisons** | Done | 6-model primary NLBS benchmark; Exp 3 cross-cohort stress tests (CMMD, LUMINA, IMDB, MIAS) |
| **Completed Ablation-Style Analyses** | Done | Within-architecture RSNA fine-tuning (GMIC, NYU); CE vs TRUST objective on shared Mammo-CLIP backbone; Category C pretrained comparison; missed-cancer overlap; cluster-aware 15-pair contrasts, 149-cluster retention & miss bounds, and nested threshold uncertainty |
| **Incomplete Component Ablations** | Not Done | Multi-seed (3–5 seeds) repetitions; component-by-component TRUST loss ablation; controlled loss ablation across all architectures; systematic preprocessing ablation; leave-one-RSNA-site-out validation; prospective reader study |

*Note.—*NLBS = NL-Breast-Screening; Exp = Experiment; CMMD = Chinese Mammography Database; LUMINA = Multi-Vendor Mammography Benchmark; IMDB = Indian Mammography DataBase; MIAS = Mammographic Image Analysis Society; GMIC = Globally-Aware Multiple Instance Classifier; NYU = New York University; CE = cross-entropy; TRUST = Threshold-Recalibrated Uncertainty-Safe Training; RSNA = Radiological Society of North America.

---

## Supplementary Figures
