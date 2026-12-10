# Final Repository Consistency Audit

**Date:** `2026-12-10`  
**Branch:** `docs/master-repo-cleanup` (branched from `origin/main` at `be2682ef5cba5e8b432e9ff350bc326149d6cfb3`)  
**Scope:** Complete documentation audit, scientific consistency correction, reproducible figure pipeline rebuild, BibTeX reconstruction, archival cleanup, and memory synchronization.

---

## A. Repository Status

- **Original `main` HEAD:** `be2682ef5cba5e8b432e9ff350bc326149d6cfb3` (`2026-12-10 13:22:33 +0600`)
- **Cleanup Branch:** `docs/master-repo-cleanup`
- **Experimental Artifacts Untouched:** `git diff main -- reports/ datasets/ src/ scripts/ tests/` is **empty** (`0` bytes changed). All locked predictions, SHA-256 provenance locks, checkpoints, manifests, and historical `research_logs/` remain unmodified.
- **Modal Compute Launched:** **None (`0` jobs, `$0.00` spent).** Live Modal balances are explicitly marked `UNVERIFIED` as of `2026-12-10` (historical records preserved with `2026-11-26` timestamps).
- **Files Archived to `old_trash/` (`4` files):**
  - `paper1_bundle_sources/Pasted text.txt` (exact duplicate of `Paper1_Master_Reference_Architecture.md`)
  - `paper1_bundle_sources/Paper1_Final_Research_Dossier.md` (superseded offline dossier snapshot)
  - `paper1_bundle_sources/Paper1_Complete_Manuscript_Dossier.md` (redundant locator stub; `paper1_bundle_sources/README.md` now links directly to root `../Paper1_Complete_Manuscript_Dossier.md`)
  - `paper1_bundle_sources/Figures/Figure_13_Exploratory_Rank_Summary_OPTIONAL.png` (internal exploratory rank plot excluded from manuscript)
- **Files Created / Reorganized / Modified:**
  - Created `RESEARCH_DOCUMENTATION_INDEX.md` (7-tier Source-of-Truth hierarchy)
  - Created `FINAL_REPOSITORY_CONSISTENCY_AUDIT.md`
  - Created `old_trash/README.md`
  - Created `paper1_bundle_sources/paper1_references.bib` (`32` active primary entries `<= 35`, `8` commented reserves) and `paper1_bundle_sources/Paper1_Reference_Audit.md`
  - Created `paper1_bundle_sources/generate_composites.py` and `paper1_bundle_sources/Data/figure_provenance.json`
  - Rewrote `paper1_bundle_sources/generate_figures.py` to read directly from all 7 locked JSON reports with strict arithmetic assertions
  - Reorganized `paper1_bundle_sources/Figures/` into `Main/` (`10` PNGs), `Supplementary/` (`6` PNGs, resolving `Figure_06` collision via `Figure_S2_Training_Regime_Comparison.png` + adding `Figure_S5_Missed_Cancer_Overlap.png` and `Figure_S6_Score_Shift_Diagnostics.png`), and `Internal/` (`Figure_Contact_Sheet.png`), plus `paper1_bundle_sources/Data/` (`4` regenerated CSVs + `figure_provenance.json`)
  - Updated `Paper1_Complete_Manuscript_Dossier.md`, `paper1_bundle_sources/README.md`, `paper1_bundle_sources/Figure_Plan_and_Captions.md`, `memory/{index,purpose,state,history}.md`, and added `HISTORICAL` banners to `Paper1_External_Validation_Research_Context.md` and `AnchorShift_Research_Context.md`

---

## B. Scientific Consistency Verification

- **Governing Thesis & Working Title:** Consistent across `RESEARCH_DOCUMENTATION_INDEX.md`, `Paper1_Complete_Manuscript_Dossier.md`, `paper1_bundle_sources/README.md`, and `Figure_Plan_and_Captions.md`.
- **Model Naming & Provenance:** Clearly distinguishes the 6 primary configurations (`ce_b5`, `trust_b5`, `gmic_pretrained`, `nyu_fourview_pretrained`, `dinov2_rsna`, `resnet50_rsna`) from the 4 expanded configurations (`gmic_rsna_finetuned`, `nyu_fourview_rsna_finetuned`, `glam_pretrained`, `end2end_cbis_ddsm`), explicitly notes that `ce_b5` and `trust_b5` share the Mammo-CLIP EfficientNet-B5 backbone, and describes `trust_b5` as an independent TRUST-style implementation evaluated under `Protocol 1` (zero target labels).
- **Denominators & Metric Separation:**
  - `primary_nlbs_metrics.csv` verified against `reports/paper1/six_model_final/six_model_summary.json`: `TP + FN = 151`, `TN + FP = 6,033`, `N = 6,184` (`5,868` clusters), with `Specificity = TN/6,033` separated from `Overall Dismissal = (TN+FN)/6,184` and full-cohort `N = 6,359` (`5,942` clusters).
  - External cohorts strictly separated: `NLBS` (Canada, population screening — ONLY screening cohort), `CMMD` (China, biopsy-enriched diagnostic), `LUMINA` (Turkey, diagnostic), `IMDB` (India, tertiary oncology / mixed diagnostic: `1,665` 4-view FFDM, Analysis A `N=284`, Analysis B `N=1,663`, `582` cross-release numeric ID collisions, `1,379` unverified negatives), and `MIAS` (UK, legacy digitized screen-film, `161` MLO pairs, `0` CC views).
- **Post-Hoc Disclosures:** Explicitly disclosed across dossier, bundle README, figure captions, and research logs that Stage C (`2026-11-20`) and primary 6-model NLBS results (`2026-11-24`) were inspected prior to subsequent expansions, while preserving strict target-label quarantine and pre-join SHA-256 prediction locks.
- **Paper 1 vs Paper 2 Separation:** Paper 1 (evaluation/benchmarking) and Paper 2 (`AnchorShift`, UPA Stage D / `Protocol 2` / `Protocol 3` pending) remain strictly separated.

---

## C. Statistical Status

- **Completed:** Patient-disjoint 2-fold OOF RSNA evaluation (`N=2,382`), `2,000`-replicate `split_cluster_id` bootstrap CIs (conditional on frozen source thresholds), paired model comparisons + McNemar tests, cluster-collapsed (`N=5,868`) and full-cohort (`N=6,359`) sensitivity analyses, Clopper-Pearson 99% upper bounds, missed-cancer Jaccard/UpSet overlap, KS distribution shift tests, and SHA-256 prediction/checkpoint locks.
- **Pending (Stage 7 Manuscript Tasks):** Multiplicity correction (or formal justification), source-threshold estimation uncertainty propagation beyond conditional target CIs, independent clinical/statistical review, complete CLAIM 2024 / STARD-AI 2025 checklist verification, and multi-seed robustness disclosure.

---

## D. Bibliography Status

- **Primary Entries:** `32` verified active entries in `paper1_bundle_sources/paper1_references.bib` (within the `35`-reference *Radiology: Artificial Intelligence* ceiling).
- **Reserve Entries:** `8` commented-out reserve entries.
- **Validation:** `32` unique citation keys, balanced braces, zero fabricated DOIs.
- **Explicitly Flagged `UNVERIFIED` Metadata:** `Shafie2026TRUST` (`arXiv:2609.00300` preprint, no journal DOI), `Pan2026LUMINA` (CVPR 2026 proceedings, no DOI), `Liu2021GLAM` (MIDL 2021 proceedings, no DOI), `Rothwell2026EightModels` (online-first, print vol/pages pending), and truncated `and others` co-author lists pending publisher XML/RIS export.
- **Closest Competing Studies & Novelty Boundary:** Explicitly positions against Schurz et al. (2025), Rothwell et al. (2026), Tourasse et al. (2026), Graham-Knight et al. (2025), Chledowski et al. (2025/2026), Gabbualoy et al. (2026), and Lotter et al. (2025) without claiming broad novelty for external validation or calibration mismatch generally.

---

## E. Figure Status

- **Main (`paper1_bundle_sources/Figures/Main/`):** `10` PNGs (`Figure_01_Study_Workflow`, `Figure_02_NLBS_Cohort_Units`, `Figure_01_Study_Design_and_Cohort_Flow_Composite`, `Figure_03_Sensitivity_vs_Specificity`, `Figure_05_Source_to_Target_Comparison`, `Figure_07_Cross_Dataset_AUROC`, `Figure_08_Cross_Dataset_Sensitivity`, `Figure_06_Cross_Cohort_Heatmaps_Composite`, `Figure_10_AUROC_Forest`, `Figure_11_Dismissal_Decomposition`).
- **Supplementary (`paper1_bundle_sources/Figures/Supplementary/`):** `6` PNGs (`Figure_04_Confusion_Matrices`, `Figure_S2_Training_Regime_Comparison`, `Figure_09_Threshold_Comparison`, `Figure_12_Original_Pretrained_Models`, `Figure_S5_Missed_Cancer_Overlap`, `Figure_S6_Score_Shift_Diagnostics`).
- **Internal (`paper1_bundle_sources/Figures/Internal/`):** `Figure_Contact_Sheet.png`.
- **Archived (`old_trash/`):** `Figure_13_Exploratory_Rank_Summary_OPTIONAL.png`.
- **Reproducibility:** `generate_figures.py` + `generate_composites.py` executed locally with exit code `0`; `figure_provenance.json` records exact source report paths and SHA-256s.

---

## F. Memory & Documentation Agreement

`memory/index.md`, `memory/purpose.md`, `memory/state.md`, `memory/history.md`, `RESEARCH_DOCUMENTATION_INDEX.md`, `Paper1_Complete_Manuscript_Dossier.md`, and `paper1_bundle_sources/README.md` are synchronized: "five external target countries, plus USA and Australia in RSNA source", IMDB/MIAS marked complete (`2026-11-26`), Paper 1 Stage 7 tasks separated from Paper 2 Stage D (`AnchorShift`), and historical context files preserved with `HISTORICAL` banners.

---

## G. Remaining Blockers & Pre-Submission Tasks

1. Complete Stage 7 statistical/reporting checks (multiplicity justification, source-threshold uncertainty discussion, CLAIM 2024 & STARD-AI 2025 checklists).
2. Expand `and others` BibTeX author lists from publisher RIS/XML exports where required by RSNA style, and verify the live RSNA *Radiology: AI* author-instructions page immediately prior to submission.
3. Paper 2 (`AnchorShift` Stage D UPA + `Protocol 3`) remains unstarted/pending.
4. Live Modal account balances are `UNVERIFIED` (last recorded `2026-11-26`).
