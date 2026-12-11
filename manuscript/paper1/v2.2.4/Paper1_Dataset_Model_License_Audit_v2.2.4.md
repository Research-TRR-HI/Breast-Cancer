# Paper 1 — Verified Dataset & Model License Compliance Audit (`v2.2.4`)

**Baseline Reference:** External Dataset/Model License Audit (`Paper1_Dataset_Model_License_Audit.md`) + live verification against upstream `LICENSE` files, repository policies, and `src/paper1/exp2_adapters.py`.  
**Repository:** `https://github.com/Research-TRR-HI/Breast-Cancer` (experimental/statistical code revision: `f85284802d82e756c10f8516c9a00c664d211e81`)

---

## 1. Verified Dataset Licenses & Governance Matrix

| Dataset | Official Portal / Source | Verified License / Access Terms | Original Ethics & Consent Documentation | Authors' Handling & Redistribution Position |
|---|---|---|---|---|
| **RSNA-SMBC** | RSNA MIRA / Kaggle (`10.1148/dataset.smbc.2024`; Trivedi et al., *Radiol Artif Intell* 2026) | **Non-commercial research use under RSNA/Kaggle Data Use Agreement (DUA); redistribution prohibited** | Retrospective de-identified multi-institution screening archives (USA & Australia); compliance for open challenge release | Accessed via official source under DUA; original DICOMs, images, and case-level dataset copies are **NOT redistributed**. Author RSNA-trained weights remain bound by RSNA DUA and are not redistributed. *(Evidence of signed/accepted DUA retained author-side: `AUTHOR ACTION REQUIRED`.)* |
| **NL-Breast-Screening (NLBS)** | Federated Research Data Repository (FRDR; Kendall et al., *Sci Data* 2025, `10.1038/s41597-025-05866-0`) | **`CC BY 4.0`** | Newfoundland and Labrador Health Research Ethics Board approval **`2025.020`** with consent waiver and DICOM date/PatientID redaction | Accessed via official FRDR release; raw DICOMs are **NOT redistributed**. Aggregate outputs and figures cite Kendall et al. per CC BY 4.0. |
| **CMMD** | The Cancer Imaging Archive (TCIA; Cui et al. `10.7937/tcia.eqde-4b16`; Cai et al., *Sci Data* 2023) | **`CC BY 4.0` subject to TCIA data usage policy and required citations** | Institutional ethics oversight and DICOM de-identification at participating Chinese clinical centers | Accessed via official TCIA archive; raw images **NOT redistributed**; both TCIA DOI and *Sci Data* paper cited cleanly (`#16–17`). |
| **LUMINA** | Open Science Framework (`osf.io/b63jc/`) / Kaggle (Pan et al., *CVPR* 2026) | **`CC BY-NC 4.0`** *(Non-Commercial ONLY — NOT unrestricted CC BY)* | Retrospective multi-vendor Turkish pathology-confirmed public benchmark release | Explicitly corrected to **`CC BY-NC 4.0`** across Title Page, Cover Letter, Declarations, and Manifest; raw images **NOT redistributed**. |
| **IMDB** | Indian Biological Images Archive (IBIA) / IBDC (Nagpal et al., *MELBA* 2026) | **IBIA Open Access under DBT Biotech-PRIDE Guidelines & FeED Protocol** *(unrestricted redistribution NOT established — do NOT rely on external MIDAS CC BY 4.0 claims)* | All India Institute of Medical Sciences Institutional Ethics Committee approval **`AIIMSA1985/06.08.2024`** with consent waiver and custom de-identification | Accessed via official IBIA portal; raw images and individual predictions **NOT redistributed**; IBIA usage-rights clarification remains flagged (`EXTERNAL ACTION REQUIRED` if third-party reuse proof is requested). |
| **MIAS v1.21** | University of Cambridge Apollo (`10.17863/CAM.105113`; Suckling et al., 1994) | **`CC BY 2.0 UK`** | Anonymized historical UK National Breast Screening Programme digitized film archive | Accessed via Cambridge Apollo repository; legacy images **NOT redistributed**; corrected cleanly to **`CC BY 2.0 UK`**. |

---

## 2. Verified Model Licenses & Pretrained vs RSNA-Trained Checkpoint Distinction

| Model Identifier(s) | Upstream Repository / Origin | Verified License / Restrictions | Checkpoint Classification & Redistribution Position |
|---|---|---|---|
| **`gmic_pretrained` / `gmic_rsna_finetuned`** | `nyukat/GMIC` (New York University) | **`AGPL-3.0`** | Pretrained `sample_model_1.p` governed by `AGPL-3.0`. Author-tuned `gmic_rsna_finetuned` weights trained on RSNA remain additionally restricted by RSNA-SMBC non-commercial/no-redistribution DUA and are **NOT redistributed**. |
| **`nyu_fourview_pretrained` / `nyu_fourview_rsna_finetuned`** | `nyukat/breast_cancer_classifier` (NYU) | **`AGPL-3.0`** | Pretrained `sample_image_model.p` governed by `AGPL-3.0`. Author-tuned `nyu_fourview_rsna_finetuned` weights trained on RSNA remain additionally bound by RSNA-SMBC DUA and are **NOT redistributed**. |
| **`glam_pretrained`** | `nyukat/GLAM` (NYU) | **Proprietary NYU non-commercial research-only `LICENSE` (explicitly states "no rights to modify this model are granted" and "no rights to sublicense or further distribute this model are granted"; README/LICENSE conflict noted)** | **CRITICAL LEGAL/COMPLIANCE FLAG:** See Section 3 forensic investigation below. Checkpoint `model_joint.ckpt` (`sha256: a647ba9176b3e11d...`) is **NOT redistributed**; rights-holder clarification drafted (`EXTERNAL ACTION REQUIRED`). |
| **`end2end_cbis_ddsm`** | `lishen/end2end-all-conv` (Shen et al.) | **`CC BY-NC-SA 4.0`** | Non-commercial ShareAlike; converted locally to TorchScript for inference only; **NOT redistributed**. |
| **`ce_b5` / `trust_b5` (UPMC Mammo-CLIP backbone)** | `shawn24/Mammo-CLIP` | **`CC BY-NC-SA 4.0`** | Frozen upstream `b5-model-best-epoch-7.tar` governed by `CC BY-NC-SA 4.0`; independently trained RSNA linear heads (`ce_b5`, `trust_b5`) remain bound by RSNA DUA + `CC BY-NC-SA 4.0` and are **NOT redistributed**. |
| **`dinov2_rsna`** | `facebookresearch/dinov2` | **`Apache-2.0`** | Frozen `ViT-S/14` backbone under `Apache-2.0`; RSNA linear head bound by RSNA-SMBC DUA and **NOT redistributed**. |
| **`resnet50_rsna`** | `pytorch/vision` (`TorchVision ResNet-50`) | **`BSD-3-Clause`** | ImageNet-1K backbone under `BSD-3-Clause`; full RSNA-fine-tuned weights bound by RSNA-SMBC DUA and **NOT redistributed**. |

---

## 3. Forensic Investigation: `nyukat/GLAM` Runtime Compatibility Patch (`src/paper1/exp2_adapters.py`)

### 3.1 Exact Upstream License Text Verified (`https://raw.githubusercontent.com/nyukat/GLAM/main/LICENSE`)
> *"Copyright 2021 New York University. All Rights Reserved. A license to use and copy this model and its documentation solely for your internal non-commercial research and evaluation purposes, without fee and without a signed licensing agreement, is hereby granted upon your download of the model, through which you agree to the following: 1) the above copyright notice, this paragraph and the following three paragraphs will prominently appear in all internal copies and modifications; 2) no rights to sublicense or further distribute this model are granted; 3) no rights to modify this model are granted; and 4) no rights to assign this license are granted. Please contact the NYU Office of Industrial Liaison at (212) 263-8178 for commercial licensing opportunities, or for further distribution, modification or license rights."*

### 3.2 Exact Code Inspected (`src/paper1/exp2_adapters.py`, lines 504–574, `build_glam_model()`)
1. **Runtime Monkey-Patch (`L518–533`):** Replaces `src.modeling.common_functions.get_max_window` in Python memory to substitute PyTorch 1.x implicit integer division (`max_linear_idx // W_map`, which raises `RuntimeError` or deprecation error on PyTorch 2.5.1) with `torch.div(max_linear_idx, W_map, rounding_mode="floor")`. No upstream GLAM source file on disk is overwritten, and numerical semantics of `max_linear_idx // W_map` remain mathematically identical (`floor` division on non-negative tensor indices).
2. **Checkpoint Integrity & Key Loading (`L545–572`):** Verifies immutable `model_joint.ckpt` SHA-256 (`a647ba9176b3e11d...`), strips trailing ZIP bytes in `/tmp` only if needed so `torch.load` reads the ZIP archive cleanly, and checks `strict=False` ONLY against an explicit allowlist of 7 unused legacy keys (`mil.mil_attn_*`, `mil.classifier_linear.weight`, `fusion_dnn.*`, `shared_rep_filter.weight`), failing immediately if any model parameter is missing or unexpectedly extra.
3. **Redistribution:** Zero redistribution of `nyukat/GLAM` code or `model_joint.ckpt` occurred (neither upstream weights nor the cloned `external/` directory are committed to GitHub or included in the submission).

### 3.3 Conservative Legal Determination
- **Technical Semantics:** Model weights (`model_joint.ckpt`) and mathematical forward-pass behavior are strictly unchanged, and execution was purely internal non-commercial academic evaluation.
- **License Ambiguity / External Blocker:** Because clause (3) of NYU's proprietary `LICENSE` explicitly states *"no rights to modify this model are granted"* (while clause (1) anomalously references *"internal copies and modifications"* and README metadata conflicts with the custom `LICENSE`), **we cannot unilaterally certify that an in-memory Python runtime monkey-patch of `common_functions.get_max_window` falls outside clause (3)**.
- **Action Taken:** GLAM's verified Category C result (`0.8006` AUROC) is preserved untouched without inventing permission or altering predictions; this compatibility patch is transparently disclosed in the Data/Code Availability audit and flagged as **`EXTERNAL ACTION REQUIRED`** with a ready-to-send clarification/permission inquiry to NYU Office of Industrial Liaison (`Paper1_Editorial_and_License_Inquiries_v2.2.4.md`).
