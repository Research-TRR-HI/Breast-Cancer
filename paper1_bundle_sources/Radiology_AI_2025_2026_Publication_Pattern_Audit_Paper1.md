# Radiology: Artificial Intelligence (RSNA) — 2025–2026 Publication-Pattern Audit for Paper 1

**Journal scope:** *Radiology: Artificial Intelligence* (RSNA) only. Other RSNA journals and other publishers are excluded.

**Purpose:** Reconstruct the publication-pattern audit previously prepared for Paper 1 so it can travel with the figure package. This is a targeted editorial audit, not a systematic review and not a guarantee of acceptance. Bibliographic links below point to DOI landing pages; a DOI landing page does not imply free full-text access.

## 1. Editorial positioning for Paper 1

### Governing thesis

**Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?**

We investigate whether existing mammography AI models can detect almost every cancer while also correctly identifying non-cancer examinations that could potentially be dismissed from unnecessary radiologist review. We examine how this ability changes when models are transferred to hospitals whose cancer labels were never used for training or threshold calibration.

### Recommended Original Research working title

*External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort.*

The question should be framed as an evaluation of whether source-selected, high-sensitivity operating thresholds transfer to an external screening cohort. Do not claim that the study proves safe autonomous dismissal, because the project is retrospective and does not measure prospective radiologist workload or patient outcomes.

## 2. Official format points to verify at submission

The prior audit of the RSNA author instructions recorded these Original Research limits:

| Item | Recorded requirement |
|---|---:|
| Main text | 3,000 words maximum |
| Structured abstract | 250 words maximum |
| Abstract headings | Purpose; Materials and Methods; Results; Conclusion |
| References | 35 maximum |
| Figures | 6 maximum |
| Tables | 4 maximum |
| Key Points | Up to 3 |
| Summary Statement | 255 characters maximum |
| Supplementary material | 12 pages maximum |

Official instructions: https://pubs.rsna.org/page/ai/author-instructions

Re-check the current author-instructions page and submission portal immediately before submission; journal requirements can change.

## 3. Recurring title patterns

Recent Original Research titles are generally descriptive and clinically specific. Common structures include:

- External testing + AI system + cancer-detection task + screening setting.
- Performance of a stated number/type of models + task + named screening population.
- Influence of acquisition parameters + AI/radiologist performance.
- Cancers detected and missed + named clinical trial.
- AI + clinical workflow role (for example, safety-net reading or triage).

Common characteristics:

1. State the modality or clinical setting.
2. State what is evaluated, rather than merely saying that AI is used.
3. Identify the population or program where useful.
4. Avoid promotional words such as “revolutionary” or unsupported universal claims.
5. Prefer precise terms such as “potential dismissal,” “triage,” or “external evaluation” over claims of safe autonomous decision-making.

## 4. Abstract pattern

Use the four structured headings: **Purpose**, **Materials and Methods**, **Results**, and **Conclusion**. A strong abstract states:

- The clinical problem and study objective.
- Retrospective/prospective design and setting.
- Cohort size and correct unit (patients, examinations, clusters, images).
- Model configurations and comparator.
- Source threshold-selection rule and external evaluation protocol.
- Primary metrics and operating point.
- Numerical results with uncertainty where available.
- A restrained conclusion that does not exceed the evidence.

For Paper 1, explicitly say target cancer labels were not used for training, checkpoint/model selection, or threshold calibration. Do not say target labels were never used: they were joined after prediction locking to evaluate the external results.

## 5. Methods and Results writing patterns

### Cohort-first methods

The recent screening studies describe program/country, study dates, screening versus diagnostic status, patient/examination counts, cancer outcome ascertainment, exclusions, and repeated-examination handling before describing the model architecture.

Paper 1 should clearly distinguish:

- 26,988 NLBS DICOM images;
- 6,359 unique StudyInstanceUIDs;
- 5,942 connected patient-like clusters;
- 6,184 matched four-view examination units;
- 5,868 clusters in the four-view cohort;
- 151 positive examinations and 149 positive clusters.

Do not call StudyInstanceUIDs patients. Explain the linkage flow and the missing PatientID/date limitations.

### Model provenance

State architecture, pretraining source, training dataset, fine-tuning status, checkpoint selection, image preprocessing, view aggregation, and threshold source. Keep original pretrained and RSNA-fine-tuned variants separate. CE and TRUST-style share a Mammo-CLIP EfficientNet-B5 backbone; they are not independent backbone architectures.

### Operating points and clinical metrics

AUROC alone is insufficient for this thesis. Report cancer sensitivity, missed cancers, specificity (correct noncancer dismissal), overall dismissal rate, and preferably false omission rate. Specificity and overall dismissal are not interchangeable: overall dismissal includes missed cancers.

### Statistical reporting

The journal's recent empirical papers use confidence intervals, paired comparisons, subgroup analyses where justified, and methods that account for repeated or clustered observations. For Paper 1, the remaining statistical audit should address cluster-aware paired inference, multiplicity correction, source-threshold uncertainty, and appropriate uncertainty for the zero-miss NYU result. Do not imply these analyses are complete until verified in the repository.

### Methods/Results alignment

Use matching subheadings. Every planned analysis in Methods should be reported in Results, including negative or null results. Avoid reporting only statistically significant findings.

## 6. Relevant 2025–2026 papers in Radiology: Artificial Intelligence

The following list was assembled from the previous targeted audit. It distinguishes primary Original Research from editorials/commentaries and related breast modalities.

### A. Mammography, screening, triage, and mammography risk

1. **Zuckerman et al. (2025).** “Evaluating the Impact of Changes in Artificial Intelligence–derived Case Scores over Time on Digital Breast Tomosynthesis Screening Outcomes.” DOI: https://doi.org/10.1148/ryai.230597. Relevant to temporal score behaviour and repeat examinations.
2. **Martiniussen et al. (2025).** “Performance of Two Deep Learning–based AI Models for Breast Cancer Detection and Localization on Screening Mammograms from BreastScreen Norway.” DOI: https://doi.org/10.1148/ryai.240039. Relevant to screening cohorts, model comparison, localization, and screen-detected versus interval cancers.
3. **Graham-Knight et al. (2025).** “External Testing of a Commercial AI Algorithm for Breast Cancer Detection at Screening Mammography.” DOI: https://doi.org/10.1148/ryai.240287. Public PDF: https://pubs.rsna.org/doi/pdf/10.1148/ryai.240287. Directly relevant external Canadian screening evaluation.
4. **Cadrin-Chênevert (2025).** “Beyond Double Reading: Multiple Deep Learning Models Enhancing Radiologist-led Breast Screening.” DOI: https://doi.org/10.1148/ryai.250125. Commentary on multiple models and radiologist-led workflow.
5. **Wang et al. (2025).** “Using Explainable AI to Characterize Features in the Mirai Mammographic Breast Cancer Risk Prediction Model.” DOI: https://doi.org/10.1148/ryai.240417. Relevant to clinically motivated explainability; Grad-CAM is not automatically required for Paper 1.
6. **Koç et al. (2025).** “MammosighTR: Nationwide Breast Cancer Screening Mammogram Dataset with BI-RADS Annotations for Artificial Intelligence Applications.” DOI: https://doi.org/10.1148/ryai.240841. Dataset-resource example; BI-RADS is not equivalent to pathology-confirmed cancer.
7. **Lotter et al. (2025).** “Influence of Mammography Acquisition Parameters on AI and Radiologist Interpretive Performance.” DOI: https://doi.org/10.1148/ryai.240861. Public full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC12649416/. Important for scanner/acquisition robustness and clustered statistical methods.
8. **Kim et al. (2025).** “Radiologist and AI Concordance in Screening Mammography and Association with Future Breast Cancer Risk.” DOI: https://doi.org/10.1148/ryai.240804. Relevant to concordance and longitudinal risk.
9. **Chang et al. (2025/2026 issue).** “Breast Cancers Detected and Missed by AI-CAD: Results from the AI-STREAM Trial.” DOI: https://doi.org/10.1148/ryai.250281. Relevant to missed-cancer analysis and prospective trial context.
10. **Moshina et al. (2026).** “Artificial Intelligence for Digital Breast Tomosynthesis Screening with and without Prior Examinations in BreastScreen Norway.” DOI: https://doi.org/10.1148/ryai.250988. Relevant to screening workflow and prior examinations.
11. **Tourasse et al. (2026).** “AI as a Safety-Net Reader for Mammograms Classified as Normal or Benign in the French Screening Program.” DOI: https://doi.org/10.1148/ryai.250989. Closest clinical motivation: low-risk mammograms and potential reduction in second-reading workload. It is an AI in Brief article, not Original Research.
12. **Zhou et al. (2026).** “A Deep Learning Model Incorporating Spatiotemporal Asymmetries on Longitudinal Mammograms to Predict Breast Cancer Risk.” DOI: https://doi.org/10.1148/ryai.250888. Relevant to mammography domain shift and external cohort evaluation.

### B. Related breast-imaging AI (ultrasound, MRI, or pathology-linked tasks)

13. **Wang et al. (2025).** “Artificial Intelligence in Breast US Diagnosis and Report Generation.” DOI: https://doi.org/10.1148/ryai.240625. Multicenter clinical workflow example; different modality.
14. **Hirsch et al. (2025).** “High-Performance Open-Source AI for Breast Cancer Detection and Localization in MRI.” DOI: https://doi.org/10.1148/ryai.240550. Open-source external validation example; MRI rather than mammography.
15. **Wu et al. (2025).** “Prediction of Early Neoadjuvant Chemotherapy Response of Breast Cancer through Deep Learning-Based Pharmacokinetic Quantification of DCE MRI.” DOI: https://doi.org/10.1148/ryai.240769. Relevant to multi-cohort external validation; different endpoint and modality.
16. **Teng et al. (2026).** “Longitudinal DCE MRI Vascular Textures: Radiologic and Biologic Insights for pCR Prediction in HER2-Negative Breast Cancer.” DOI: https://doi.org/10.1148/ryai.250734. Relevant to independent hospital testing.
17. **Zhao et al. (2026).** “Clinic-aligned Dual Distillation of Video and Image Foundation Models for Automated Breast Cancer US Diagnosis.” DOI: https://doi.org/10.1148/ryai.250600. Relevant to multi-center testing, ablations, and multiplicity correction; ultrasound and new method.
18. **Zhou et al. (2026).** “Radiopathomic Graph Deep Learning for Multiscale Spatial-Contextual Modeling of Intratumoral Heterogeneity to Predict Breast Cancer Response to Neoadjuvant Therapy.” DOI: https://doi.org/10.1148/ryai.250760. Relevant to external validation and clinical endpoints.
19. **Han et al. (2026).** “Tumor-preserving Deformable Registration of Longitudinal Breast DCE MRI during Neoadjuvant Chemotherapy.” DOI: https://doi.org/10.1148/ryai.250789. Relevant to internal/external cohorts; different technical task.
20. **Cantone et al. (2026).** “DeepVEST: Deep Learning–based Vessel Segmentation and Erasure on Breast MR Images for Improved Lesion Assessment.” DOI: https://doi.org/10.1148/ryai.250630. Relevant to reader-study design; MRI task.

### C. Commentaries and editorials

21. **Milch and Lee (2025).** “Establishing the Evidence Needed for AI-driven Mammography Screening.” DOI: https://doi.org/10.1148/ryai.250152. Public full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC12127946/.
22. **Lee and Bae (2025).** “Beyond the Image: How Acquisition Parameters Influence AI and Radiologists in Screening Mammography.” DOI: https://doi.org/10.1148/ryai.250770.
23. **Editorial (2025).** “Are AI Models Using Shortcuts to Detect Breast Cancer Risk?” DOI: https://doi.org/10.1148/ryai.250798.
24. **Editorial (2025).** “Mapping the AI Mind: What the AI-STREAM Trial Reveals about Cancers Detected and Missed.” DOI: https://doi.org/10.1148/ryai.251002.
25. **Yao and Chae (2026).** “Artificial Intelligence as a Triage Partner in Breast Cancer Screening.” DOI: https://doi.org/10.1148/ryai.260493. Public full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC13430027/.

## 7. Closest overlap and novelty boundary

The most important direct comparators for Paper 1 are Graham-Knight (external Canadian screening AI), Martiniussen (two screening models), AI-STREAM (cancers detected and missed), Moshina (DBT screening workflow), and Tourasse (AI safety-net reader). Lotter is central for acquisition-related performance differences.

The French safety-net paper already studies low-risk mammograms and potential workload reduction. Therefore, Paper 1 must not claim that AI-based dismissal is a new idea. The candidate distinction is the **source-only RSNA threshold-selection protocol**, transferred unchanged to an external Canadian screening cohort, with a multi-model comparison of cancer sensitivity, missed cancers, specificity/correct noncancer dismissal, and overall dismissal.

The paper must not claim universal reliability across unseen hospitals based on one external screening program. It must not claim prospective workload reduction or autonomous safety. NLBS is the only population-screening external cohort; CMMD and LUMINA are diagnostic, IMDB is tertiary-oncology/diagnostic with inadequate negative follow-up for many cases, and MIAS is legacy digitized film.

## 8. Recommended Paper 1 figure and table approach

The RSNA Original Research figure/table limits recorded in the previous audit are six figures and four tables. Keep the main paper selective and place detailed training-regime, threshold, and secondary-cohort analyses in supplementary material where permitted.

Suggested main-paper visual story:

1. Study workflow and target-label quarantine.
2. NLBS cohort construction with images/studies/examinations/clusters clearly distinguished.
3. Sensitivity versus specificity (correct noncancer dismissal) at the frozen RSNA 98% threshold.
4. Confusion matrices or dismissal decomposition (not both if space is tight).
5. Source-to-target comparison and AUROC uncertainty.
6. Secondary cross-cohort stress-test heatmap, clearly separating screening from diagnostic and legacy-film cohorts.

## 9. Claims and visualizations not supported by the available summary data

Do not manufacture ROC curves, precision-recall curves, calibration plots, score-distribution histograms, Grad-CAM maps, patient-level missed-cancer UpSet plots, or subgroup/fairness figures from aggregate tables. These require the actual per-examination prediction scores, metadata, or exact per-cancer error-membership files. The current figure package intentionally omits them.

The GMIC and NYU original-versus-RSNA-fine-tuned comparisons are **retrospective training-regime comparisons**, not controlled causal ablations: one selected checkpoint per configuration and earlier NLBS results had already been inspected. Label them accurately and preferably place them in Supplementary Figures.

## 10. Final editorial advice

Write a hypothesis-driven Original Research paper, not a catalogue of model scores. The core result is the tension between retaining cancer examinations and correctly dismissing noncancer-labelled examinations when source-selected thresholds are transferred to an external screening cohort. Report specificity and overall dismissal separately. State the limitations of the external cohort, reference standard, patient-like linkage, scanner homogeneity, small number of positive examinations, and retrospective design. Negative results are central evidence and must remain visible.
