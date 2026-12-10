# Paper 1 — RSNA Figure and Manuscript Asset Package

This ZIP contains the available Paper 1 manuscript documents, the 2025–2026 RSNA journal-pattern audit copy, the master reference architecture source, 13 data-derived figure candidates, plotting code, and plotted-data CSVs.

## Governing thesis

**Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?**

We investigate whether existing mammography AI models can detect almost every cancer while also correctly identifying non-cancer examinations that could potentially be dismissed from unnecessary radiologist review. We examine how this ability changes when models are transferred to hospitals whose cancer labels were never used for training or threshold calibration.

## Folder contents

- `Paper1_Complete_Manuscript_Dossier.md` — locator/version manifest for the canonical repository dossier. The canonical full dossier is linked inside this file. The exact full offline snapshot available in this conversation is included separately as `Paper1_Final_Research_Dossier.md`.
- `Paper1_Final_Research_Dossier.md` — full offline dossier snapshot available in the conversation.
- `Radiology_AI_2025_2026_Publication_Pattern_Audit_Paper1.md` — reconstructed offline copy of the prior RSNA journal-pattern audit.
- `Paper1_Master_Reference_Architecture.md` — the master reference-architecture Markdown supplied in the latest attachment.
- `Pasted text.txt` — original supporting attachment, retained unchanged.
- `Figure_Plan_and_Captions.md` — recommended placement, captions, and main-versus-supplementary selection.
- `generate_figures.py` — reproducible Matplotlib plotting script.
- `Figures/` — 13 PNG figure candidates plus CSVs containing the plotted aggregate values.

## Figure selection guidance

The journal's Original Research format was previously audited as allowing up to six figures. A practical main-paper selection is:

1. `Figure_01_Study_Design_and_Cohort_Flow_Composite.png` (or its two source panels separately)
2. `Figure_03_Sensitivity_vs_Specificity.png`
3. `Figure_11_Dismissal_Decomposition.png`
4. `Figure_05_Source_to_Target_Comparison.png`
5. `Figure_10_AUROC_Forest.png`
6. `Figure_06_Cross_Cohort_Heatmaps_Composite.png` (or supplementary if space/clinical scope is a concern)

Move `Figure_04_Confusion_Matrices.png`, `Figure_06_Training_Regime_Comparison.png`, `Figure_09_Threshold_Comparison.png`, and `Figure_12_Original_Pretrained_Models.png` to Supplementary Figures unless the manuscript's final story calls for a different selection.

`Figure_13_Exploratory_Rank_Summary_OPTIONAL.png` is not recommended for the manuscript. It ranks raw point estimates without accounting for uncertainty or clinical priorities.

## Scientific cautions

1. **Do not equate specificity and overall dismissal.** Specificity is correct noncancer dismissal. Overall dismissal includes missed cancers.
2. The 6,184 NLBS four-view examination units are not 6,184 verified independent patients. The dossier documents 5,868 patient-like clusters in this cohort.
3. NLBS is the only external population-screening cohort. CMMD and LUMINA are diagnostic, IMDB is tertiary-oncology/diagnostic with substantial negative-follow-up limitations, and MIAS is legacy digitized film.
4. The GMIC and NYU original-versus-RSNA-fine-tuned comparisons are retrospective single-checkpoint training-regime comparisons, not controlled causal ablations.
5. The source-to-target plot compares RSNA out-of-fold source estimates with NLBS target values descriptively. Explain the calibration/evaluation design in the caption.
6. Do not claim prospective workload reduction or safe autonomous dismissal. These experiments are retrospective.
7. ROC/PR curves, calibration plots, score histograms, patient-level missed-cancer UpSet plots, subgroup analyses, and Grad-CAM figures were not created because the necessary per-examination scores, overlap membership, or metadata were not present in the aggregate dossier used for this package.

## Data and reproduction

The plotted values were transcribed from `Paper1_Final_Research_Dossier.md` and the repository dossier summary. Run:

```bash
python generate_figures.py
```

Dependencies: Python 3, NumPy, Matplotlib, and Pillow (Pillow is only needed for the composite image step, which can be run separately).

**Before submission:** regenerate every figure from the locked, machine-readable CSV/JSON artifacts in the repository, check all denominators and model labels, and confirm all confidence intervals and cluster-aware analyses against the final statistical audit. The current PNGs are manuscript-planning candidates, not a substitute for a final artifact-based rerun.

## Source and version notes

- Repository: https://github.com/Research-TRR-HI/Breast-Cancer
- Main commit checked: `1ace52ef79dc6090a1ca5eaaa5a0ce9875208c59` (2026-11-26)
- Canonical complete dossier: https://github.com/Research-TRR-HI/Breast-Cancer/blob/main/Paper1_Complete_Manuscript_Dossier.md

## Files intentionally not included

The earlier generated `paper1_references.bib` artifact could not be recovered as a downloadable byte file in this packaging session. It is not recreated from partial excerpts, to avoid giving you a fabricated or incomplete BibTeX library. The prior reference-architecture attachment is included; request a fresh BibTeX rebuild if you want that file in the package.

The AI-rendered variants of the charts are also excluded. Several contained text/count rendering errors or watermark metadata. This package uses programmatically plotted figures instead.
