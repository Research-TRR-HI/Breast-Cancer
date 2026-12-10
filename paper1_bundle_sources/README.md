# Paper 1 — RSNA Figure and Manuscript Asset Package

This directory contains the active Paper 1 manuscript-writing assets, journal-pattern audit, reference architecture, BibTeX/reference audit, reproducible plotting scripts, plotted-data CSVs, and organized figure outputs.

> **Canonical Dossier:** There are zero competing dossier files inside `paper1_bundle_sources/`. Always use the single canonical repository dossier at [`../Paper1_Complete_Manuscript_Dossier.md`](../Paper1_Complete_Manuscript_Dossier.md) (and see [`../RESEARCH_DOCUMENTATION_INDEX.md`](../RESEARCH_DOCUMENTATION_INDEX.md) for the 7-tier Source-of-Truth hierarchy). Superseded snapshots (`Paper1_Final_Research_Dossier.md`, `Paper1_Complete_Manuscript_Dossier.md` stub, `Pasted text.txt`) and `Figure_13_Exploratory_Rank_Summary_OPTIONAL.png` are archived in [`../old_trash/`](../old_trash/README.md).

## Governing thesis & working title

- **Governing thesis:** **Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?**
  We investigate whether existing mammography AI models can detect almost every cancer while also correctly identifying non-cancer examinations that could potentially be dismissed from unnecessary radiologist review, and how this ability changes when models are transferred to hospitals whose cancer labels were never used for training or threshold calibration.
- **Working manuscript title:** **External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort.**
- **Target journal:** RSNA *Radiology: Artificial Intelligence* (Original Research).

## Folder contents

- [`../Paper1_Complete_Manuscript_Dossier.md`](../Paper1_Complete_Manuscript_Dossier.md) — **Canonical complete dossier** (single source of human-readable truth).
- [`Radiology_AI_2025_2026_Publication_Pattern_Audit_Paper1.md`](Radiology_AI_2025_2026_Publication_Pattern_Audit_Paper1.md) — RSNA *Radiology: Artificial Intelligence* 2025–2026 publication-pattern audit.
- [`Paper1_Master_Reference_Architecture.md`](Paper1_Master_Reference_Architecture.md) — Master reference-architecture Markdown.
- [`Figure_Plan_and_Captions.md`](Figure_Plan_and_Captions.md) — Recommended placement, captions, and main-versus-supplementary selection.
- [`generate_figures.py`](generate_figures.py) & `generate_composites.py` — Reproducible Matplotlib plotting and composite-figure scripts.
- `Data/` — Plotted aggregate CSVs (`primary_nlbs_metrics.csv`, `cross_dataset_metrics.csv`, `original_pretrained_experiment2.csv`, `training_regime_comparison.csv`).
- `Figures/` — Reorganized into `Figures/Main/`, `Figures/Supplementary/`, and `Figures/Internal/`.
- `paper1_references.bib` & `Paper1_Reference_Audit.md` — Verified BibTeX bibliography and reference audit.

## Figure selection guidance

The journal's Original Research format was audited as allowing up to six figures:
- **`Figures/Main/`:** `Figure_01_Study_Design_and_Cohort_Flow_Composite.png`, `Figure_03_Sensitivity_vs_Specificity.png`, `Figure_05_Source_to_Target_Comparison.png`, `Figure_06_Cross_Cohort_Heatmaps_Composite.png`, `Figure_10_AUROC_Forest.png`, `Figure_11_Dismissal_Decomposition.png`.
- **`Figures/Supplementary/`:** `Figure_04_Confusion_Matrices.png`, `Figure_06_Training_Regime_Comparison.png`, `Figure_09_Threshold_Comparison.png`, `Figure_12_Original_Pretrained_Models.png` (plus standalone panels where applicable).
- **`Figures/Internal/`:** `Figure_Contact_Sheet.png` and internal planning panels.
- **Archived (`../old_trash/`):** `Figure_13_Exploratory_Rank_Summary_OPTIONAL.png` (ranks point estimates without uncertainty or clinical priorities).

## Post-hoc disclosures & scientific cautions

1. **Post-hoc protocol extensions:** Stage C (`ce_b5`, `trust_b5` on NLBS) was observed on `2026-11-20` before adding the 4 models in the primary 6-model benchmark (`2026-11-21`), and primary 6-model NLBS results were observed on `2026-11-24` before launching Exp 1–3 (`2026-11-24`–`2026-11-26`). Disclose openly as post-hoc protocol extensions protected by label-blind inference manifests and pre-join SHA-256 prediction locks.
2. **Do not equate specificity and overall dismissal.** Specificity is correct non-cancer dismissal (`TN / (TN + FP)`). Overall dismissal (`(TN + FN) / N`) includes missed cancers.
3. **NLBS units:** The `6,184` NLBS four-view examination units are not `6,184` verified independent patients; there are `5,868` patient-like clusters (`6,359` unique StudyInstanceUIDs / `5,942` clusters in the full view-agnostic cohort). Never merge `6,184` and `6,359` denominators without explicit labels.
4. **NLBS is the ONLY external population-screening cohort.** CMMD and LUMINA are diagnostic, IMDB is tertiary-oncology/diagnostic with `97.7%` of negatives lacking follow-up, and MIAS is legacy digitized film.
5. **Single-checkpoint regime comparisons:** GMIC and NYU original-versus-RSNA-fine-tuned comparisons are retrospective single-checkpoint training-regime comparisons, not controlled causal ablations.
6. **Descriptive source-to-target comparison:** Source RSNA estimates come from 2-fold OOF cross-fitting on `val_calib`, whereas external metrics use thresholds frozen on full `val_calib`. Explain this design in captions.
7. **No autonomous clinical safety or prospective workload claim:** All evaluations are retrospective.

## Data and reproduction

```bash
python generate_figures.py
python generate_composites.py
```

Dependencies: Python 3, NumPy, Matplotlib, and Pillow (for composite generation).

**Before submission:** Regenerate every figure and table directly from the locked, machine-readable CSV/JSON artifacts in `../reports/paper1/`, and verify all confidence intervals and cluster-aware analyses against the final Stage 7 statistical audit.
