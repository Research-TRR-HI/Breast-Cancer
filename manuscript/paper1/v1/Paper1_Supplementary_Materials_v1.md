# Paper 1 — Supplementary Materials (v1)

**Manuscript Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort  
**Governing Research Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Supplementary Methods & Provenance

### S1. Full Model Provenance and Cryptographic Locks
All model checkpoints and examination-level prediction CSVs were hashed using SHA-256 prior to joining protected target outcome labels.

| Model ID | Backbone / Repository | Training / Pretraining | Checkpoint SHA-256 | Frozen RSNA `tau_98` | Frozen RSNA `tau_95` |
|---|---|---|---|---:|---:|
| `ce_b5` | Mammo-CLIP EffNet-B5 (`shawn24/Mammo-CLIP`) | UPMC pretrain + RSNA `train` (20 ep, BCE, `lr=3e-5`) | `adf1443455ee1b507485ee4b7f64932d5cf6f59bb6afcf11b9f415c634372d22` | 0.096193 | 0.124415 |
| `trust_b5` | Mammo-CLIP EffNet-B5 | UPMC pretrain + RSNA `train` (20 ep, Focal + Dynamic Dismissal `m=0.10, lambda=0.05`) | `63388d790ce9cf8a8287adc7724358ced392a69b332ce1a5e46972750faa51cb` | 0.179548 | 0.195463 |
| `dinov2_rsna` | DINOv2 ViT-S/14 (`Apache-2.0`) | `LVD-142M` frozen + linear head on RSNA `train` (best ep 2) | `b141c2631ca8e54e5d233239823aafaf18fa3f5d8c62c755339888f41f67d5f5` | 0.183436 | 0.206516 |
| `resnet50_rsna` | `torchvision` ResNet-50 (`IMAGENET1K_V2`) | ImageNet-1K -> full RSNA `train` fine-tune (best ep 2) | `ed620c61e38ce47ceac99d73fb1b02c2dae4946552e4469f5395f19b2a0c9d32` | 0.000993 | 0.006931 |
| `gmic_pretrained` | `nyukat/GMIC` `sample_model_1.p` (`AGPL-3.0`) | NYU (229,426 exams, 2010–2017); 0 RSNA training | `3b792e6de22fdccd34a43b4c1cc87a94f5f4fa8aed42722dce4e4badac347991` | 0.028874 | 0.046641 |
| `nyu_fourview_pretrained` | `nyukat/breast_cancer_classifier` `sample_image_model.p` | NYU (229,426 exams, 2010–2017); 0 RSNA training (10-TTA) | `9a1d97f93493ea2007c00e6c1805dfa634cbc321ecdeba2c2adecd351e86b014` | 0.021428 | 0.034991 |
| `gmic_rsna_finetuned` | `nyukat/GMIC` partial fine-tune | NYU pretrain + RSNA `train` (10.63M/14.11M params, best ep 1) | `11efb7c65f773fc7f4f7a7bf8b0620c276c63536a3e7e7b2bf84eed6024146d5` | 0.130208 | 0.158398 |
| `nyu_fourview_rsna_finetuned` | NYU Four-View `head_only` | NYU pretrain + RSNA `train` (533,520 head params, best ep 5) | `b42a8b7d623210cd88369b402981b4d1050ea72052851c656c0bbd380532b00e` | 0.047732 | 0.069086 |
| `glam_pretrained` | NYU GLAM `model_joint.ckpt` | NYU (2010–2017); 0 RSNA training | `a647ba9176b3e11d2dec7252054504f33856bcabb2bbe763432d3d20e7c65aec` | Cat C only | Cat C only |
| `end2end_cbis_ddsm` | Shen End2End ResNet-50 | CBIS-DDSM digitized film (`S10`); Keras -> TorchScript | `1c93c4c3ff7f997cc235140340181995d0219162cecd0bf495381b777a2389be` | Cat C only | Cat C only |

### S2. Statistical Methods Details
- **RSNA 2-Fold Out-of-Fold (OOF) Evaluation:** `val_calib` (`N = 2,382` patients; `97` cancers) was stratified 50/50 by `(cancer, site_id)` (`seed = 42`) into `fold_a` (`1,191` patients; `49` cancers) and `fold_b` (`1,191` patients; `48` cancers). Thresholds from each fold were evaluated on the opposite fold to obtain independent source-side sensitivity and dismissal estimates, whereas full `val_calib` (`97` cancers) was used to freeze external operating thresholds (`tau_98`, `tau_95`) to avoid single-fold zero-miss degeneracy.
- **Bootstrap Confidence Intervals:** External 95% CIs were computed using `B = 2,000` cluster bootstrap replicates (`seed = 42`) resampled over `split_cluster_id`. These intervals are conditional on the frozen source thresholds and do not propagate finite-sample threshold estimation variance from RSNA `val_calib`.
- **Exact Definitions:** Sensitivity = `TP / (TP + FN)`; Specificity = `TN / (TN + FP)`; Overall Dismissal = `(TN + FN) / N`; False Omission Rate (FOR) = `FN / (TN + FN)`.

---

## Supplementary Tables

### Table S1. RSNA Source Evaluation (`val_calib`, `N = 2,382` Patients, `97` Cancers — 2-Fold Patient-Disjoint OOF)

| Model | Source Family | RSNA AUROC (95% CI) | RSNA AUPRC (95% CI) | OOF `@98%` Sens (Missed) | OOF `@98%` Dismissal | OOF `@95%` Sens (Missed) | OOF `@95%` Dismissal |
|---|---|---|---|---|---|---|---|
| `ce_b5` | RSNA-Sup | 0.7428 (0.6930, 0.7882) | 0.1064 (0.0785, 0.1504) | 98.97% (1) | 11.67% | 89.69% (10) | 29.09% |
| `trust_b5` | RSNA-Sup | 0.7442 (0.6939, 0.7896) | 0.1072 (0.0794, 0.1500) | 98.97% (1) | 12.80% | 89.69% (10) | 29.43% |
| `dinov2_rsna` | RSNA-Sup | 0.6302 (0.5791, 0.6802) | 0.0684 (0.0482, 0.1110) | 96.91% (3) | 7.77% | 95.88% (4) | 14.11% |
| `resnet50_rsna` | RSNA-Sup | 0.6580 (0.6046, 0.7098) | 0.0869 (0.0609, 0.1346) | 97.94% (2) | 7.51% | 95.88% (4) | 14.02% |
| `gmic_pretrained` | NYU-Pretrained | 0.8301 (0.7885, 0.8710) | 0.2509 (0.1719, 0.3346) | 98.97% (1) | 13.39% | 91.75% (8) | 38.54% |
| `nyu_fourview_pretrained` | NYU-Pretrained | 0.7721 (0.7211, 0.8200) | 0.1924 (0.1296, 0.2813) | 96.91% (3) | 6.76% | 96.91% (3) | 14.57% |
| `gmic_rsna_finetuned` | RSNA-FT (Exp 1) | 0.8570 (0.8177, 0.8936) | 0.3132 (0.2193, 0.4060) | 96.91% (3) | 21.70% | 95.88% (4) | 39.50% |
| `nyu_fourview_rsna_finetuned` | RSNA-FT (Exp 1) | 0.8013 (0.7549, 0.8450) | 0.2362 (0.1605, 0.3322) | 98.97% (1) | 9.32% | 92.78% (7) | 32.70% |

### Table S2. NLBS Secondary Sensitivity Analyses: 95% Source Thresholds, Full Cohort (`N = 6,359`), and Cluster-Collapsed (`N = 5,868`)

| Model | 4-View `@95%` Sens (Missed) | 4-View `@95%` Dismissal | Full Cohort (`N=6,359`) AUROC | Full `@98%` Sens / Dismissal | Cluster-Collapsed (`N=5,868`, 149 pos) AUROC | Cluster `@98%` Sens |
|---|---:|---:|---:|---|---:|---:|
| `ce_b5` | 80.13% (30) | 49.66% | 0.7101 | 90.07% / 30.62% | 0.7045 | 89.93% |
| `trust_b5` | 80.79% (29) | 49.29% | 0.7052 | 84.77% / 39.77% | 0.6997 | 84.56% |
| `dinov2_rsna` | 94.04% (9) | 17.43% | 0.6301 | 98.01% / 9.66% | 0.6252 | 97.99% |
| `resnet50_rsna` | 84.77% (23) | 19.78% | 0.6452 | 97.35% / 5.38% | 0.6363 | 97.32% |
| `gmic_pretrained` | 93.38% (10) | 38.47% | 0.8554 | 97.35% / 24.69% | 0.8505 | 97.32% |
| `nyu_fourview_pretrained` | 99.34% (1) | 15.60% | Excluded (4-view) | Excluded | 0.7890 | 100.00% |
| `gmic_rsna_finetuned` | 92.05% (12) | 40.96% | 0.8637 | 96.03% / 33.65% | 0.8578 | 95.97% |
| `nyu_fourview_rsna_finetuned` | 91.39% (13) | 35.22% | Excluded (4-view) | Excluded | 0.7816 | 96.64% |

### Table S3. Experiment 2 — Original Pretrained Models (Category C Threshold-Independent Evaluation on NLBS)

| Model ID | 4-View (`N=6,184`) AUROC (95% CI) | 4-View AUPRC (95% CI) | Full Cohort (`N=6,359`) AUROC | Cluster-Collapsed (`N=5,868`) AUROC |
|---|---|---|---|---|
| `gmic_pretrained` | 0.8541 (0.8187, 0.8874) | 0.3437 (0.2660, 0.4240) | 0.8554 (0.8205, 0.8883) | 0.8505 (0.8141, 0.8844) |
| `glam_pretrained` | 0.8006 (0.7613, 0.8371) | 0.1163 (0.0891, 0.1608) | 0.8019 (0.7635, 0.8383) | 0.7953 (0.7556, 0.8325) |
| `nyu_fourview_pretrained` | 0.7925 (0.7551, 0.8280) | 0.1490 (0.1066, 0.2118) | Excluded (4-view) | 0.7890 (0.7524, 0.8242) |
| `end2end_cbis_ddsm` | 0.5292 (0.4796, 0.5783) | 0.0446 (0.0295, 0.0777) | 0.5286 (0.4782, 0.5777) | 0.5312 (0.4826, 0.5792) |

### Table S4. Experiment 3 — CMMD (China) & LUMINA (Turkey) Diagnostic Stress Tests

| Cohort | Model | AUROC (95% CI) | AUPRC (95% CI) | `@98%` Sens (Missed) | `@98%` Below-Thr | `@95%` Sens (Missed) |
|---|---|---|---|---|---|---|
| **CMMD 4-View** (`N=826`, 765 pos) | `ce_b5` | 0.6414 (0.5768, 0.7065) | 0.9583 (0.9430, 0.9719) | 48.76% (392) | 52.78% | 35.29% (495) |
| **CMMD 4-View** | `trust_b5` | 0.6474 (0.5832, 0.7121) | 0.9588 (0.9437, 0.9724) | 45.36% (418) | 56.42% | 38.43% (471) |
| **CMMD 4-View** | `dinov2_rsna` | 0.6567 (0.5810, 0.7285) | 0.9558 (0.9376, 0.9711) | 70.98% (222) | 30.75% | 59.08% (313) |
| **CMMD 4-View** | `resnet50_rsna` | 0.4741 (0.4071, 0.5392) | 0.9303 (0.9074, 0.9511) | 99.35% (5) | 0.61% | 95.29% (36) |
| **CMMD 4-View** | `gmic_rsna_finetuned` | 0.7059 (0.6520, 0.7574) | 0.9699 (0.9580, 0.9796) | 96.86% (24) | 3.51% | 93.07% (53) |
| **CMMD 4-View** | `nyu_fourview_rsna_finetuned` | 0.7137 (0.6559, 0.7699) | 0.9674 (0.9505, 0.9801) | 92.94% (54) | 7.51% | 81.57% (141) |
| **CMMD Full** (`N=1,775`, 1,310 pos) | `gmic_rsna_finetuned` | 0.7671 (0.7450, 0.7894) | 0.9075 (0.8929, 0.9211) | 94.81% (68) | 8.96% | 91.15% (116) |
| **LUMINA Full** (`N=468`, 218 pos) | `ce_b5` | 0.6693 (0.6186, 0.7206) | 0.6654 (0.6017, 0.7345) | 95.87% (9) | 2.35% | 93.12% (15) |
| **LUMINA Full** | `trust_b5` | 0.6708 (0.6201, 0.7230) | 0.6688 (0.6052, 0.7366) | 94.04% (13) | 3.42% | 93.12% (15) |
| **LUMINA Full** | `dinov2_rsna` | 0.5730 (0.5216, 0.6241) | 0.5879 (0.5184, 0.6606) | 92.20% (17) | 6.62% | 86.70% (29) |
| **LUMINA Full** | `resnet50_rsna` | 0.5753 (0.5209, 0.6274) | 0.5713 (0.5035, 0.6410) | 89.91% (22) | 10.68% | 77.52% (49) |
| **LUMINA Full** | `gmic_rsna_finetuned` | 0.7426 (0.6943, 0.7879) | 0.7800 (0.7283, 0.8279) | 93.58% (14) | 5.34% | 91.74% (18) |

### Table S5. Experiment 3 Expansion — IMDB India (Matched 4-View FFDM)

| Analysis & Subset | Model | AUROC (95% CI) | AUPRC | `@98%` TP/TN/FP/FN | `@98%` Sens | `@98%` Spec | `@95%` Sens (Missed) |
|---|---|---|---|---|---|---|---:|
| **Analysis A (`r2`, `N=223`, 192 pos/31 ben)** | `ce_b5` | 0.5061 (0.3935, 0.6210) | 0.8649 | 175/3/28/17 | 91.15% | 9.68% | 83.85% (31) |
| **Analysis A (`r2`, `N=223`)** | `trust_b5` | 0.5040 (0.3917, 0.6169) | 0.8634 | 170/3/28/22 | 88.54% | 9.68% | 85.42% (28) |
| **Analysis A (`r2`, `N=223`)** | `dinov2_rsna` | 0.5204 (0.4076, 0.6290) | 0.8822 | 190/0/31/2 | 98.96% | 0.00% | 98.96% (2) |
| **Analysis A (`r2`, `N=223`)** | `resnet50_rsna` | 0.5632 (0.4509, 0.6653) | 0.8817 | 189/0/31/3 | 98.44% | 0.00% | 89.58% (20) |
| **Analysis A (`r2`, `N=223`)** | `gmic_rsna_finetuned` | 0.5109 (0.4081, 0.6093) | 0.8824 | 185/0/31/7 | 96.35% | 0.00% | 91.67% (16) |
| **Analysis A (`r2`, `N=223`)** | `nyu_fourview_rsna_finetuned` | 0.5576 (0.4500, 0.6680) | 0.8909 | 191/0/31/1 | 99.48% | 0.00% | 94.27% (11) |
| **Analysis B (Combined `N=1,663`, 252 pos)** | `ce_b5` / `trust_b5` | 0.5444 / 0.5421 | 0.1779 / 0.1773 | 235/168/1243/17 / 230/207/1204/22 | 93.25% / 91.27% | 11.91% / 14.67% | 87.70% (31) / 88.89% (28) |
| **Analysis B (Combined `N=1,663`)** | `dinov2` / `resnet50` | 0.5102 / 0.5182 | 0.1660 / 0.1760 | 250/5/1406/2 / 248/18/1393/4 | 99.21% / 98.41% | 0.35% / 1.28% | 99.21% (2) / 90.08% (25) |
| **Analysis B (Combined `N=1,663`)** | `gmic_ft` / `nyu_ft` | 0.5180 / 0.5154 | 0.1694 / 0.1661 | 244/60/1351/8 / 251/12/1399/1 | 96.83% / 99.60% | 4.25% / 0.85% | 92.86% (18) / 94.84% (13) |

### Table S6. Experiment 3 Expansion — MIAS UK (`N = 161` Legacy Screen-Film Pairs, `52` Malignant)

| Model | AUROC (95% CI) | AUPRC (95% CI) | `@98%` TP/TN/FP/FN | `@98%` Sens (95% CI) | `@98%` Spec | `@98%` Below-Thr / FOR | `@95%` Sens (Missed) |
|---|---|---|---|---|---|---|---|
| `ce_b5` | 0.5258 (0.4360, 0.6191) | 0.3426 (0.2613, 0.4654) | 49/13/96/3 | 94.23% (86.79, 100.00) | 11.93% | 9.94% / 18.75% | 86.54% (7) |
| `trust_b5` | 0.5319 (0.4435, 0.6247) | 0.3419 (0.2619, 0.4646) | 45/26/83/7 | 86.54% (76.19, 95.31) | 23.85% | 20.50% / 21.21% | 86.54% (7) |
| `dinov2_rsna` | 0.5567 (0.4505, 0.6529) | 0.3981 (0.3005, 0.5340) | 4/101/8/48 | 7.69% (1.69, 15.56) | 92.66% | 92.55% / 32.21% | 5.77% (49) |
| `resnet50_rsna` | 0.4486 (0.3530, 0.5492) | 0.3064 (0.2252, 0.4144) | 34/33/76/18 | 65.38% (52.50, 78.18) | 30.28% | 31.68% / 35.29% | 28.85% (37) |
| `gmic_rsna_finetuned` | 0.5453 (0.4502, 0.6397) | 0.3965 (0.2941, 0.5244) | 8/102/7/44 | 15.38% (6.00, 26.23) | 93.58% | 90.68% / 30.14% | 13.46% (45) |

### Table S7. Incomplete Ablations and Transparency Disclosure

| Category | Status | Description |
|---|---|---|
| **Completed Comparisons** | Done | 6-model primary NLBS benchmark; Exp 3 cross-cohort stress tests (CMMD, LUMINA, IMDB, MIAS) |
| **Completed Ablation-Style Analyses** | Done | Within-architecture RSNA fine-tuning (GMIC, NYU); CE vs TRUST loss on shared Mammo-CLIP backbone; Category C pretrained comparison; missed-cancer overlap |
| **Incomplete Component Ablations** | Not Done | Multi-seed (3–5 seeds) repetitions; component-by-component TRUST loss ablation; controlled loss ablation across all architectures; systematic preprocessing ablation; leave-one-RSNA-site-out validation; prospective reader study |

---

## Supplementary Figures and Legends

- **Figure S1 (`Figure_04_Confusion_Matrices.png`):** Six-model confusion matrices at frozen RSNA 98% thresholds on the NLBS four-view cohort (`N = 6,184`; `151` cancers).
- **Figure S2 (`Figure_S2_Training_Regime_Comparison.png`):** Original pretrained versus RSNA-fine-tuned GMIC and NYU Four-View comparisons across AUROC, AUPRC, sensitivity, specificity, dismissal, and missed cancers (`N = 6,184`).
- **Figure S3 (`Figure_09_Threshold_Comparison.png`):** Comparison of frozen RSNA 98% versus 95% sensitivity thresholds on NLBS (`N = 6,184`).
- **Figure S4 (`Figure_12_Original_Pretrained_Models.png`):** Experiment 2 Category C threshold-independent AUROC and AUPRC comparison on NLBS (`N = 6,184`).
- **Figure S5 (`Figure_S5_Missed_Cancer_Overlap.png`):** Missed-cancer overlap across the six primary models at frozen RSNA 98% thresholds (`151` cancers; `121/151` detected by all models).
- **Figure S6 (`Figure_S6_Score_Shift_Diagnostics.png`):** Class-wise median score shifts (`NLBS - RSNA`) and two-sample Kolmogorov-Smirnov statistics comparing NLBS (`N = 6,184`) against RSNA `val_calib` (`N = 2,382`).
