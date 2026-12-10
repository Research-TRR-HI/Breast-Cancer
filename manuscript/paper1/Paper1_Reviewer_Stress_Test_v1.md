# Paper 1 — Independent Reviewer Stress Test (v1)

**Manuscript:** *External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort* (`Paper1_Full_Draft_v1.md`)  
**Governing Question:** *Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?*

---

## Reviewer 1 — Breast-Imaging Clinician

### Assessment Questions & Findings

1. **Is the clinical task clearly defined and is dismissal clinically meaningful?**
   - **Addressed:** Yes. The Introduction and Methods define the rule-out triage task clearly (`score < tau` proposed dismissal vs `score >= tau` retained for radiologist review) and separate specificity (correctly dismissed noncancer exams) from overall dismissal (which includes missed cancers).
   - **Residual Gap:** The study is retrospective and does not measure actual radiologist reading time, recall rate, or interval cancers; the draft explicitly avoids claiming clinical safety or workload reduction.

2. **Could the proposed dismissal result in cancer-positive examinations being overlooked?**
   - **Addressed:** Yes, and this is the central finding. Even `gmic_pretrained` (AUROC `0.8541`) missed `4/151` cancers (`97.35%` sensitivity), while `ce_b5` and `trust_b5` missed `15/151` and `23/151` cancers.
   - **Unresolved:** Lesion-level clinical characteristics (histology, tumor size, breast density, screen-detected vs interval status) of the missed cancers are not analyzed because those metadata fields were not available in the locked evaluation tables.

3. **Are the external datasets clinically comparable?**
   - **Addressed:** The manuscript explicitly separates NLBS (the sole external population-screening cohort) from CMMD, LUMINA (diagnostic), IMDB (tertiary oncology with `61.9%` prior-cancer follow-up in `r1`), and MIAS (1994 digitized screen-film) and never pools them.

4. **Is the discussion understandable to a general radiologist?**
   - **Addressed:** Plain English is used throughout; technical terms (AUROC, AUPRC, Kolmogorov-Smirnov, Jaccard similarity) are explained without unnecessary ML jargon.

---

## Reviewer 2 — Medical AI Researcher

### Assessment Questions & Findings

1. **Are model configurations, training provenance, and threshold protocols reproducible?**
   - **Addressed:** Table 2 and Supplementary Table S1 document exact pretraining sources, RSNA training/fine-tuning status, input resolutions, view-aggregation rules, SHA-256 checkpoint hashes, and frozen RSNA `tau_98` / `tau_95` thresholds.
   - **Addressed:** `ce_b5` and `trust_b5` are explicitly identified as sharing the Mammo-CLIP EfficientNet-B5 backbone, and `trust_b5` is disclosed as an independent PyTorch implementation evaluated zero-target-label (`Protocol 1`), not the original authors' target-recalibrated `Protocol 3`.
   - **Addressed:** `nyu_fourview_pretrained` is disclosed as a single public checkpoint (`sample_image_model.p`), not the published 100-model clinical ensemble.

2. **Are the ablation-style analyses scientifically valid?**
   - **Addressed:** Within-architecture fine-tuning comparisons (GMIC, NYU) are explicitly qualified as retrospective single-checkpoint training-regime comparisons rather than controlled causal ablations.
   - **Unresolved:** Single-seed training (`seed = 42`), lack of component-by-component TRUST loss ablation, lack of multi-architecture loss ablations, and lack of leave-one-RSNA-site-out splits remain open limitations (disclosed in Discussion and Supplementary Table S7).

3. **Is the contribution distinguishable from prior mammography benchmarking without overclaiming?**
   - **Addressed:** Discussion positions the work against Schurz et al. (2025), Lotter et al. (2025), Graham-Knight et al. (2025), Rothwell et al. (2026), Chłędowski et al. (2025), and Gabbualoy et al. (2026), claiming only the specific source-frozen `98%`-sensitivity triage evaluation and paired error/threshold-transfer analysis rather than broad novelty for external validation or calibration mismatch.

---

## Reviewer 3 — Statistical Reviewer

### Assessment Questions & Findings

1. **Are sample units, denominators, and cluster definitions consistent?**
   - **Addressed:** NLBS distinguishes `26,988` images, `6,359` unique `StudyInstanceUID`s (`5,942` clusters), and `6,184` matched four-view examinations (`5,868` clusters, `151` cancers, `149` positive clusters). Sensitivity analyses on `N = 6,359` and `N = 5,868` are reported in Supplementary Table S2.
   - **Addressed:** IMDB separates Analysis A (`N = 284` pathology-confirmed) from Analysis B (`N = 1,663` exploratory) and notes `582` cross-release numeric ID collisions.

2. **Are confidence intervals and paired comparisons interpreted correctly?**
   - **Addressed:** External 95% CIs use `2,000`-replicate cluster bootstrap over `split_cluster_id`, and the manuscript explicitly states they are **conditional on the frozen source thresholds** and do not propagate finite-sample threshold estimation uncertainty from RSNA `val_calib` (`97` cancers).
   - **Unresolved (Publication-Blocking if Unaddressed):**
     1. **Multiplicity Correction:** Formal family-wise error rate or false-discovery-rate adjustment across paired model contrasts and multi-cohort comparisons has not yet been applied (flagged in `Paper1_Author_Confirmation_Checklist_v1.md`).
     2. **Source-Threshold Variance:** Joint source-plus-target bootstrap propagation was not performed.
     3. **Small Positive Sample Size:** `151` NLBS cancers (`149` clusters) and `52` MIAS cancers yield wide CIs for sensitivity and Clopper-Pearson upper bounds (`0.77%–3.76%` on NLBS), precluding universal safety guarantees.
     4. **Post-Hoc Design:** Earlier NLBS results were observed before launching Exp 1–3; openly disclosed as post-hoc extensions protected by pre-join SHA-256 prediction locks.

---

## Overall Verdict & Readiness Summary

- **Journal Compliance Verified:**
  - Summary Statement: `246` characters (<= 255, zero abbreviations).
  - Structured Abstract: `246` words (<= 250; Purpose, Materials and Methods, Results, Conclusion).
  - Main Body (Introduction–Discussion): `2,655` words (<= 3,000; Intro `343` <= 400; Methods `786` <= 800; Results `837` <= 1,000; Discussion `689` <= 800).
  - References: `29` (<= 35).
  - Main Tables: `4` (<= 4).
  - Main Figures: `6` (<= 6).
- **Remaining Pre-Submission Blockers:** Author confirmation of IRB/ethics, funding, conflicts, CRediT roles, software versions, BibTeX full co-author strings, formal multiplicity policy, and completed CLAIM 2024 / STARD-AI 2025 checklist Word document.
