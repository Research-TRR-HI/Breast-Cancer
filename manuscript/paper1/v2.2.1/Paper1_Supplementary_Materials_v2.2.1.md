# Paper 1 — Supplementary Materials (v2.2.1)

**Manuscript Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort  
**Governing Research Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Supplementary Methods & Provenance

### S1. Full Model Provenance, Preprocessing Details, and Cryptographic Locks
All DICOM images were decoded with Modality and Value-of-Interest (VOI) lookup tables (pydicom) with MONOCHROME1 photometric inversion so high pixel intensity uniformly represents dense breast tissue. MIAS 8-bit landscape images (chest wall at top) were rotated 90 degrees upright (L counter-clockwise, R clockwise) and rescaled to uint16.
- **RSNA-Trained Pipeline (ce_b5, trust_b5, dinov2_rsna, resnet50_rsna):** Right-breast images (ImageLaterality == R) were horizontally mirrored; breast masks were segmented via border-median thresholding, hole filling, and 9x9 morphological closing, cropped with a 10% margin, and quantized to lossless uint16 (1520x912 bilinear resize; 0 NLBS crop fallbacks). ce_b5 and trust_b5 normalized per-image to [0, 1] and standardized (mean 0.3089279, std 0.25053555); dinov2_rsna padded square and resized to 518x518 with ImageNet normalization; resnet50_rsna resized to 854x512 with ImageNet normalization. View-agnostic models evaluated all associated DICOM images (26,157 in primary NLBS four-view; 26,988 full NLBS) and aggregated by study maximum.
- **NYU/GMIC Pipelines (gmic_pretrained, gmic_rsna_finetuned, nyu_fourview_pretrained, nyu_fourview_rsna_finetuned):** Border-median background subtraction, uint16 rescaling, chest-wall alignment (fliplr), optimal-center cropping (2944x1920 GMIC; 2677x1942 craniocaudal [CC] and 2974x1748 mediolateral oblique [MLO] NYU Four-View), and per-image z-score standardization. Fine-tuned checkpoints (gmic_rsna_finetuned best epoch 1 on train_calib, AUROC 0.8733; nyu_fourview_rsna_finetuned best epoch 5 on train_calib, AUROC 0.8056; dinov2_rsna epoch 2; resnet50_rsna epoch 2) were selected on RSNA train_calib. NYU Four-View models evaluated the 24,736 canonical four-view images (4 x 6,184) using 10 test-time augmentations (seed 0) and max(L, R) study scoring.

| Model ID | Backbone / Repository | Training / Pretraining | Checkpoint SHA-256 | Frozen RSNA tau_98 | Frozen RSNA tau_95 |
|---|---|---|---|---:|---:|
| ce_b5 | Mammo-CLIP EffNet-B5 (shawn24/Mammo-CLIP) | UPMC pretrain + RSNA train (20 ep, BCE, lr=3e-5) | adf1443455ee1b507485ee4b7f64932d5cf6f59bb6afcf11b9f415c634372d22 | 0.096193 | 0.124415 |
| trust_b5 | Mammo-CLIP EffNet-B5 (TRUST-style) | UPMC pretrain + RSNA train (20 ep, Focal + Dismissal m=0.10, lam=0.05) | 63388d790ce9cf8a8287adc7724358ced392a69b332ce1a5e46972750faa51cb | 0.179548 | 0.195463 |
| dinov2_rsna | DINOv2 ViT-S/14 (Apache-2.0) | LVD-142M frozen + linear head on RSNA train (best ep 2) | b141c2631ca8e54e5d233239823aafaf18fa3f5d8c62c755339888f41f67d5f5 | 0.183436 | 0.206516 |
| resnet50_rsna | torchvision ResNet-50 (IMAGENET1K_V2) | ImageNet-1K + full RSNA train fine-tune (best ep 2) | ed620c61e38ce47ceac99d73fb1b02c2dae4946552e4469f5395f19b2a0c9d32 | 0.000993 | 0.006931 |
| gmic_pretrained | nyukat/GMIC sample_model_1.p (AGPL-3.0) | NYU (229,426 exams, 2010–2017); 0 RSNA training | 3b792e6de22fdccd34a43b4c1cc87a94f5f4fa8aed42722dce4e4badac347991 | 0.028874 | 0.046641 |
| nyu_fourview_pretrained | nyukat/breast_cancer_classifier sample_image_model.p | NYU (229,426 exams, 2010–2017); 0 RSNA training (10 TTA) | 9a1d97f93493ea2007c00e6c1805dfa634cbc321ecdeba2c2adecd351e86b014 | 0.021428 | 0.034991 |
| gmic_rsna_finetuned | nyukat/GMIC partial fine-tune | NYU pretrain + RSNA train (10.63M/14.11M params, best ep 1) | 11efb7c65f773fc7f4f7a7bf8b0620c276c63536a3e7e7b2bf84eed6024146d5 | 0.130208 | 0.158398 |
| nyu_fourview_rsna_finetuned | NYU Four-View head_only | NYU pretrain + RSNA train (533,520 head params, best ep 5) | b42a8b7d623210cd88369b402981b4d1050ea72052851c656c0bbd380532b00e | 0.047732 | 0.069086 |
| glam_pretrained | NYU GLAM model_joint.ckpt | NYU (2010–2017); 0 RSNA training (1152x896) | a647ba9176b3e11d2dec7252054504f33856bcabb2bbe763432d3d20e7c65aec | Cat C only | Cat C only |
| end2end_cbis_ddsm | Shen End2End ResNet-50 | CBIS-DDSM digitized film (S10); TorchScript (1152x896) | 1c93c4c3ff7f997cc235140340181995d0219162cecd0bf495381b777a2389be | Cat C only | Cat C only |

### S2. Cluster-Aware Statistical Audit & Uncertainty Methodology
All statistical procedures were executed with the versioned `v2.2.1` reproducibility pipeline and verified across all six automated determinism and leakage checks (seed = 42, B = 2,000 bootstrap replicates, R_perm = 50,000 permutations, resolution floor 1/50,001 = 0.00002). Examination-level Clopper-Pearson 99% upper bounds on false omission rate assume independent dismissed examinations and are reported alongside cluster-bootstrap 95% CIs (marked degenerate when FN = 0) and separate cluster-level 99% upper bounds on positive clusters with >=1 missed cancer (N = 149). Paired 15-pair contrasts use unadjusted shared paired cluster-bootstrap 95% CIs across all endpoints, cluster-level sign-flip permutation across 149 positive clusters (assuming independent clusters and within-cluster sign symmetry under H0), and Obuchowski-family cluster-adjusted Z tests across 5,868 clusters evaluated via log-domain normal survival and log10 Holm-Bonferroni adjustment (Table S7); unadjusted 50,000-permutation P values serve only as finite-resolution sensitivity cross-checks (P <= 0.00002). Kolmogorov-Smirnov D statistics and median shifts are descriptive only; naive KS P values are omitted.

---

## Supplementary Tables

### Table S1. RSNA Source Evaluation (val_calib, N = 2,382 Patients, 97 Cancers — 2-Fold Patient-Disjoint OOF)

| Model | Source Family | RSNA AUROC (95% CI) | RSNA AUPRC (95% CI) | OOF @98% Sens (Missed) | OOF @98% Dismissal | OOF @95% Sens (Missed) | OOF @95% Dismissal |
|---|---|---|---|---|---|---|---|
| ce_b5 | RSNA-Sup | 0.7428 (0.6930, 0.7882) | 0.1064 (0.0785, 0.1504) | 98.97% (1) | 11.67% | 89.69% (10) | 29.09% |
| trust_b5 | RSNA-Sup | 0.7442 (0.6939, 0.7896) | 0.1072 (0.0794, 0.1500) | 98.97% (1) | 12.80% | 89.69% (10) | 29.43% |
| dinov2_rsna | RSNA-Sup | 0.6302 (0.5791, 0.6802) | 0.0684 (0.0482, 0.1110) | 96.91% (3) | 7.77% | 95.88% (4) | 14.11% |
| resnet50_rsna | RSNA-Sup | 0.6580 (0.6046, 0.7098) | 0.0869 (0.0609, 0.1346) | 97.94% (2) | 7.51% | 95.88% (4) | 14.02% |
| gmic_pretrained | NYU-Pretrained | 0.8301 (0.7885, 0.8710) | 0.2509 (0.1719, 0.3346) | 98.97% (1) | 13.39% | 91.75% (8) | 38.54% |
| nyu_fourview_pretrained | NYU-Pretrained | 0.7721 (0.7211, 0.8200) | 0.1924 (0.1296, 0.2813) | 96.91% (3) | 6.76% | 96.91% (3) | 14.57% |
| gmic_rsna_finetuned | RSNA-FT (Exp 1) | 0.8570 (0.8177, 0.8936) | 0.3132 (0.2193, 0.4060) | 96.91% (3) | 21.70% | 95.88% (4) | 39.50% |
| nyu_fourview_rsna_finetuned | RSNA-FT (Exp 1) | 0.8013 (0.7549, 0.8450) | 0.2362 (0.1605, 0.3322) | 98.97% (1) | 9.32% | 92.78% (7) | 32.70% |

### Table S2. Exact Binomial, FOR Cluster Bootstrap, Cluster-Miss UB (149), and Nested Cluster Bootstrap 95% CIs on NLBS (N = 6,184, Frozen 98%)

| Model | Exam CP95 Sens (151), % | Cluster All-Ret (149) & CP95, % | Exam FOR (FN/Dis) & Cluster 95% CI | Exam FOR CP99 / Clust Miss CP99 UB, % | Nested tau_98 95% CI | Nested 95% CI Sens, % | Nested 95% CI Spec / Dis, % |
|---|---|---|---|---|---|---|---|
| ce_b5 | (84.15, 94.33) | 134/149 (83.94, 94.26) | 0.80% (0.43, 1.21) | 1.41 / 17.24 | (0.075850, 0.138102) | (73.51, 98.73) | (15.40, 57.24) / (15.08, 56.42) |
| trust_b5 | (78.03, 90.09) | 126/149 (77.74, 89.96) | 0.94% (0.58, 1.34) | 1.50 / 23.57 | (0.136995, 0.230669) | (64.73, 98.73) | (14.38, 66.39) / (14.09, 65.58) |
| dinov2_rsna | (94.30, 99.59) | 146/149 (94.23, 99.58) | 0.50% (0.00, 1.16) | 1.67 / 6.58 | (0.173670, 0.224307) | (90.19, 100.00) | (6.87, 24.36) / (6.72, 24.05) |
| resnet50_rsna | (93.36, 99.27) | 145/149 (93.27, 99.26) | 1.21% (0.29, 2.54) | 3.47 / 7.59 | (0.000897, 0.007065) | (82.16, 99.35) | (4.67, 21.00) / (4.60, 20.81) |
| gmic_pretrained | (93.36, 99.27) | 145/149 (93.27, 99.26) | 0.27% (0.06, 0.57) | 0.77 / 7.59 | (0.017923, 0.071638) | (89.37, 99.37) | (12.56, 53.62) / (12.28, 52.68) |
| nyu_fourview_pretrained | (97.59, 100.00) | 149/149 (97.55, 100.00) | 0.00% (Degen, FN=0) | 3.76 / 3.04 | (0.021115, 0.039805) | (96.18, 100.00) | (1.62, 22.42) / (1.59, 21.94) |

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

*Note on Exp 1 Cluster-All-Retained Rule (149 positive clusters):* gmic_rsna_finetuned retained 143/149 (95.97%; CP95: 91.44%, 98.51%; cluster-miss CP99 UB 9.50%); nyu_fourview_rsna_finetuned retained 144/149 (96.64%; CP95: 92.34%, 98.90%; cluster-miss CP99 UB 8.56%).

### Table S4. Experiment 2 — Original Pretrained Models (Category C Threshold-Independent Evaluation on NLBS)

| Model ID | 4-View (N=6,184) AUROC (95% CI) | 4-View AUPRC (95% CI) | Full Cohort (N=6,359) AUROC | Cluster-Collapsed (N=5,868) AUROC |
|---|---|---|---|---|
| gmic_pretrained | 0.8541 (0.8187, 0.8874) | 0.3437 (0.2660, 0.4240) | 0.8554 (0.8205, 0.8883) | 0.8505 (0.8141, 0.8844) |
| glam_pretrained | 0.8006 (0.7613, 0.8371) | 0.1163 (0.0891, 0.1608) | 0.8019 (0.7635, 0.8383) | 0.7953 (0.7556, 0.8325) |
| nyu_fourview_pretrained | 0.7925 (0.7551, 0.8280) | 0.1490 (0.1066, 0.2118) | Excluded (4-view) | 0.7890 (0.7524, 0.8242) |
| end2end_cbis_ddsm | 0.5292 (0.4796, 0.5783) | 0.0446 (0.0295, 0.0777) | 0.5286 (0.4782, 0.5777) | 0.5312 (0.4826, 0.5792) |

*Pairwise Category C ΔAUROC point differences (and 95% bootstrap CIs):* gmic - glam = +0.0535 (+0.0257, +0.0801); gmic - nyu = +0.0617 (+0.0264, +0.0971); nyu - glam = -0.0082 (-0.0386, +0.0229); gmic - end2end = +0.3249 (+0.2653, +0.3823); glam - end2end = +0.2714 (+0.2146, +0.3291); nyu - end2end = +0.2633 (+0.2077, +0.3200).

### Table S5. Experiment 3 — CMMD (China) & LUMINA (Turkey) Diagnostic Stress Tests

| Cohort | Model | AUROC (95% CI) | AUPRC (95% CI) | @98% Sens (Missed) | @98% Below-Thr | @95% Sens (Missed) |
|---|---|---|---|---|---|---|
| **CMMD 4-View** (N=826, 765 pos) | ce_b5 | 0.6414 (0.5768, 0.7065) | 0.9583 (0.9430, 0.9719) | 48.76% (392) | 52.78% | 35.29% (495) |
| **CMMD 4-View** | trust_b5 | 0.6474 (0.5832, 0.7121) | 0.9588 (0.9437, 0.9724) | 45.36% (418) | 56.42% | 38.43% (471) |
| **CMMD 4-View** | dinov2_rsna | 0.6567 (0.5810, 0.7285) | 0.9558 (0.9376, 0.9711) | 70.98% (222) | 30.75% | 59.08% (313) |
| **CMMD 4-View** | resnet50_rsna | 0.4741 (0.4071, 0.5392) | 0.9303 (0.9074, 0.9511) | 99.35% (5) | 0.61% | 95.29% (36) |
| **CMMD 4-View** | gmic_rsna_finetuned | 0.7059 (0.6520, 0.7574) | 0.9699 (0.9580, 0.9796) | 96.86% (24) | 3.51% | 93.07% (53) |
| **CMMD 4-View** | nyu_fourview_rsna_finetuned | 0.7137 (0.6559, 0.7699) | 0.9674 (0.9505, 0.9801) | 92.94% (54) | 7.51% | 81.57% (141) |
| **CMMD Full** (N=1,775, 1,310 pos) | gmic_rsna_finetuned | 0.7671 (0.7450, 0.7894) | 0.9075 (0.8929, 0.9211) | 94.81% (68) | 8.96% | 91.15% (116) |
| **LUMINA Full** (N=468, 218 pos) | ce_b5 | 0.6693 (0.6186, 0.7206) | 0.6654 (0.6017, 0.7345) | 95.87% (9) | 2.35% | 93.12% (15) |
| **LUMINA Full** | trust_b5 | 0.6708 (0.6201, 0.7230) | 0.6688 (0.6052, 0.7366) | 94.04% (13) | 3.42% | 93.12% (15) |
| **LUMINA Full** | dinov2_rsna | 0.5730 (0.5216, 0.6241) | 0.5879 (0.5184, 0.6606) | 92.20% (17) | 6.62% | 86.70% (29) |
| **LUMINA Full** | resnet50_rsna | 0.5753 (0.5209, 0.6274) | 0.5713 (0.5035, 0.6410) | 89.91% (22) | 10.68% | 77.52% (49) |
| **LUMINA Full** | gmic_rsna_finetuned | 0.7426 (0.6943, 0.7879) | 0.7800 (0.7283, 0.8279) | 93.58% (14) | 5.34% | 91.74% (18) |

### Table S6. Experiment 3 Expansion — IMDB India (4-View FFDM: r1, r2, Combined) & MIAS UK (Legacy Film)

| Cohort & Subset | Model | AUROC (95% CI) | AUPRC | @98% TP/TN/FP/FN | @98% Sens | @98% Spec | @95% Sens (Missed) |
|---|---|---|---|---|---|---|---:|
| **IMDB A (r2, N=223)** | ce_b5 / trust_b5 | 0.5061 / 0.5040 | 0.8649 / 0.8634 | 175/3/28/17 / 170/3/28/22 | 91.15% / 88.54% | 9.68% / 9.68% | 83.85% (31) / 85.42% (28) |
| **IMDB A (r2, N=223)** | dinov2 / resnet50 | 0.5204 / 0.5632 | 0.8822 / 0.8817 | 190/0/31/2 / 189/0/31/3 | 98.96% / 98.44% | 0.00% / 0.00% | 98.96% (2) / 89.58% (20) |
| **IMDB A (r2, N=223)** | gmic_ft / nyu_ft | 0.5109 / 0.5576 | 0.8824 / 0.8909 | 185/0/31/7 / 191/0/31/1 | 96.35% / 99.48% | 0.00% / 0.00% | 91.67% (16) / 94.27% (11) |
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

*Note.—*AUROC = area under the receiver operating characteristic curve; Sens = sensitivity; Spec = specificity; Dis = overall dismissal; pp = percentage points; Clust = within-cluster sign-flip permutation test; DEFF = intra-cluster design effect (`sum(S_c^2) / n_disc_exams`); Unadj Perm = unadjusted 50,000-replicate Monte Carlo sign-flip sensitivity check (resolution floor `1/50,001 = 0.00002`, not Holm-adjusted). All Holm adjustments apply per 15-pair family (`alpha = 0.05`) evaluated in log10 domain for Z tests.

### Table S8. Completed vs. Incomplete Ablations Disclosure

| Category | Status | Scope |
|---|---|---|
| **Completed Comparisons** | Done | 6-model primary NLBS benchmark; Exp 3 cross-cohort stress tests (CMMD, LUMINA, IMDB, MIAS) |
| **Completed Ablation-Style Analyses** | Done | Within-architecture RSNA fine-tuning (GMIC, NYU); CE vs TRUST objective on shared Mammo-CLIP backbone; Category C pretrained comparison; missed-cancer overlap; cluster-aware 15-pair contrasts, 149-cluster retention & miss bounds, & nested threshold uncertainty (v2.2.1 statistical audit) |
| **Incomplete Component Ablations** | Not Done | Multi-seed (3–5 seeds) repetitions; component-by-component TRUST loss ablation; controlled loss ablation across all architectures; systematic preprocessing ablation; leave-one-RSNA-site-out validation; prospective reader study |

---

## Supplementary Figures

- **Figure S1.** Six-model confusion matrices at frozen RSNA 98% thresholds on the NLBS four-view cohort (N = 6,184; 151 cancers).
- **Figure S2.** Original pretrained versus RSNA-fine-tuned GMIC and NYU Four-View comparisons across AUROC, AUPRC, sensitivity, specificity, dismissal, and missed cancers (N = 6,184).
- **Figure S3.** Comparison of frozen RSNA 98% versus 95% sensitivity thresholds on NLBS (N = 6,184).
- **Figure S4.** Experiment 2 Category C threshold-independent AUROC and AUPRC comparison on NLBS (N = 6,184).
- **Figure S5.** Missed-cancer overlap across the six primary models at frozen RSNA 98% thresholds (151 cancers; 121/151 retained by all models).
- **Figure S6.** Class-wise median score shifts (NLBS minus RSNA) and descriptive two-sample Kolmogorov-Smirnov D statistics comparing NLBS (N = 6,184) against RSNA val_calib (N = 2,382); inferential P values are omitted due to NLBS clustering.
