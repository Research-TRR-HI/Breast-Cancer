# Research Documentation Index & Source-of-Truth Hierarchy

**Repository:** `https://github.com/Research-TRR-HI/Breast-Cancer` (`docs/master-repo-cleanup` / `main`)  
**Last Updated:** `2026-12-12`  
**Scope:** Two-paper breast cancer screening AI program — **Paper 1** (Source-Frozen External Evaluation Benchmark) and **Paper 2** (*AnchorShift*, strictly separate Stage D unlabeled-target adaptation).

---

## 7-Tier Source-of-Truth Hierarchy

When any numbers, denominators, model counts, or status statements conflict across documents, resolve them strictly by tier (Tier 1 overrides Tier 2, and so on down to Tier 7):

| Tier | Category | Canonical Purpose | Key Locations |
|---|---|---|---|
| **Tier 1** | **Locked Machine-Readable Artifacts & Manifests** | Cryptographic SHA-256 locks, pre-join predictions, JSON/CSV metrics, and deterministic dataset manifests | `reports/paper1/six_model_final/`, `reports/paper1/expanded/`, `reports/stage_b/`, `reports/stage_c/`, `datasets/` |
| **Tier 2** | **Study Protocols & Analysis Plans** | Frozen primary protocols and documented post-hoc protocol extensions | `studies/paper1/protocol_v1.md`, `model_manifest.yaml`, `eval_config.yaml`, `analysis_plan.md`, `specialist_finetuning_protocol_v1.md`, `expanded_three_experiment_protocol_v1.md` |
| **Tier 3** | **Canonical Master Manuscript Dossier** | Single consolidated human-readable synthesis of all Paper 1 methods, datasets, models, results, billing, and statistical audit | [`Paper1_Complete_Manuscript_Dossier.md`](Paper1_Complete_Manuscript_Dossier.md) |
| **Tier 4** | **Chronological Research Logs** | Immutable dated execution & audit records (`2026-11-17` through `2026-11-26`) | [`research_logs/README.md`](research_logs/README.md) & `research_logs/YYYY-MM-DD_*.md` |
| **Tier 5** | **Persistent Agent Memory** | Live workspace state, program purpose, index, and session history | [`memory/state.md`](memory/state.md), [`memory/index.md`](memory/index.md), [`memory/purpose.md`](memory/purpose.md), [`memory/history.md`](memory/history.md), [`memory/personality.md`](memory/personality.md) |
| **Tier 6** | **Manuscript-Writing, Figure & Reference Assets** | Plotting scripts, plotted CSVs, figure layout, BibTeX references, and journal-pattern audits | [`paper1_bundle_sources/README.md`](paper1_bundle_sources/README.md), `paper1_bundle_sources/{Figures,Data}/`, `paper1_references.bib`, `Paper1_Reference_Audit.md` |
| **Tier 7** | **Historical Context Briefs & Archived Snapshots** | Superseded early design briefs (preserved with `HISTORICAL` banners) and archived duplicates/stubs | [`Paper1_External_Validation_Research_Context.md`](Paper1_External_Validation_Research_Context.md), [`AnchorShift_Research_Context.md`](AnchorShift_Research_Context.md), [`old_trash/README.md`](old_trash/README.md) |

---

## Complete Documentation & Artifact Catalog

### Tier 1 — Locked Reports & Dataset Manifests
- **Primary 6-Model NLBS Benchmark:** [`reports/paper1/six_model_final/six_model_summary.md`](reports/paper1/six_model_final/six_model_summary.md), `six_model_summary.json`, `locked_nlbs/`
- **Experiment 1 (RSNA Fine-Tuned Specialists):** `reports/paper1/expanded/exp1/agent1_handoff.json`, `gmic_rsna_finetuned_*`, `nyu_fourview_rsna_finetuned_*`
- **Experiment 2 (Original Pretrained Category C):** [`reports/paper1/expanded/exp2/exp2_summary.md`](reports/paper1/expanded/exp2/exp2_summary.md), `exp2_summary.json`
- **Experiment 3 (CMMD & LUMINA):** [`reports/paper1/expanded/exp3/eval/exp3_summary.md`](reports/paper1/expanded/exp3/eval/exp3_summary.md), `exp3_summary.json`
- **Experiment 3 Expansion (IMDB India & MIAS UK):** [`reports/paper1/expanded/exp3/imdb_mias/final_external_expansion_summary.md`](reports/paper1/expanded/exp3/imdb_mias/final_external_expansion_summary.md), `imdb_results.{md,json}`, `imdb_execution_summary.md`, `mias_results.md`
- **Baseline Stage B & C (Immutable):** `reports/stage_b/rsna_{ce,trust}_eval_results.json`, `reports/stage_c/nlbs_zero_label_results.{json,md}`
- **Dataset Manifests:** `datasets/rsna/`, `datasets/nlbs/`, `datasets/paper1/`, `datasets/exp3_meta/`

### Tier 2 — Protocols (`studies/paper1/`)
- [`studies/paper1/README.md`](studies/paper1/README.md) — Study directory overview
- [`studies/paper1/protocol_v1.md`](studies/paper1/protocol_v1.md) — Primary source-frozen 6-model protocol
- [`studies/paper1/model_manifest.yaml`](studies/paper1/model_manifest.yaml) & [`studies/paper1/eval_config.yaml`](studies/paper1/eval_config.yaml) — Frozen model/eval specs
- [`studies/paper1/analysis_plan.md`](studies/paper1/analysis_plan.md) — Primary statistical & denominator plan
- [`studies/paper1/specialist_finetuning_protocol_v1.md`](studies/paper1/specialist_finetuning_protocol_v1.md) — Post-hoc Exp 1 specialist fine-tuning protocol
- [`studies/paper1/expanded_three_experiment_protocol_v1.md`](studies/paper1/expanded_three_experiment_protocol_v1.md) — Post-hoc Exp 1–3 protocol & literature matrix

### Tier 3 — Canonical Dossier
- [`Paper1_Complete_Manuscript_Dossier.md`](Paper1_Complete_Manuscript_Dossier.md) — Governing thesis, working title, complete dataset/model/result tables (including Specificity + Overall Dismissal & `6,359` vs `6,184` denominator separation), statistical audit status, historical Modal billing ledger, and manuscript blueprint.

### Tier 4 — Research Logs (`research_logs/`)
- [`research_logs/README.md`](research_logs/README.md) — Index of all 31 chronological execution & audit logs (`2026-11-17` to `2026-11-26`), including `2026-11-25_paper1_expanded_phase2_execution_complete.md` and `2026-11-26_paper1_exp3_imdb_mias_expansion.md`.

### Tier 5 — Persistent Agent Memory (`memory/`)
- [`memory/state.md`](memory/state.md) — Live track status (Paper 1 computational work complete, Stage 7 statistical/publication tasks pending; Paper 2 Stage D UPA pending)
- [`memory/index.md`](memory/index.md) — Detailed workspace directory & file map
- [`memory/purpose.md`](memory/purpose.md) — Two-paper mission, anti-salami-slicing rules, and session startup protocol
- [`memory/history.md`](memory/history.md) — Reverse-chronological session log
- [`memory/personality.md`](memory/personality.md) — Developer communication style

### Tier 6 — Manuscript-Writing Assets (`paper1_bundle_sources/`)
- [`paper1_bundle_sources/README.md`](paper1_bundle_sources/README.md) — Asset package guide, figure selection, and scientific cautions
- [`paper1_bundle_sources/Paper1_Master_Reference_Architecture.md`](paper1_bundle_sources/Paper1_Master_Reference_Architecture.md) — Master reference architecture
- [`paper1_bundle_sources/Radiology_AI_2025_2026_Publication_Pattern_Audit_Paper1.md`](paper1_bundle_sources/Radiology_AI_2025_2026_Publication_Pattern_Audit_Paper1.md) — RSNA *Radiology: AI* publication pattern audit
- [`paper1_bundle_sources/Figure_Plan_and_Captions.md`](paper1_bundle_sources/Figure_Plan_and_Captions.md) — Main vs. supplementary figure placement & captions
- `paper1_bundle_sources/generate_figures.py` & `paper1_bundle_sources/generate_composites.py` — Reproducible plotting & composite scripts
- `paper1_bundle_sources/Figures/{Main,Supplementary,Internal}/` & `paper1_bundle_sources/Data/` — Reorganized figure outputs and plotted CSVs
- `paper1_bundle_sources/paper1_references.bib` & `paper1_bundle_sources/Paper1_Reference_Audit.md` — Verified BibTeX bibliography and reference audit
- **Paper 1 Submission Manuscripts (`manuscript/paper1/`):** Versioned packages `v1/`, `v2/`, `v2.1/`, `v2.2/`, `v2.2.1/`, `v2.2.2/`, `v2.2.3/` (preserved untouched), and latest finalized submission compliance package [`manuscript/paper1/v2.2.4/Paper1_QC_and_Rendering_Audit_v2.2.4.md`](manuscript/paper1/v2.2.4/Paper1_QC_and_Rendering_Audit_v2.2.4.md), [`Paper1_Dataset_Model_License_Audit_v2.2.4.md`](manuscript/paper1/v2.2.4/Paper1_Dataset_Model_License_Audit_v2.2.4.md), & [`Paper1_Submission_Package_Manifest_v2.2.4.json`](manuscript/paper1/v2.2.4/Paper1_Submission_Package_Manifest_v2.2.4.json) (`8` RSNA Editorial Manager `.docx` files + `Paper1_Submission_DOCX_v2.2.4_FINAL.zip`)

### Tier 7 — Historical Briefs & Archive
- [`Paper1_External_Validation_Research_Context.md`](Paper1_External_Validation_Research_Context.md) — Historical `2026-11-21` Paper 1 design brief (with `HISTORICAL` banner)
- [`AnchorShift_Research_Context.md`](AnchorShift_Research_Context.md) — Historical `2026-11-17` Paper 2 brief (with `HISTORICAL` banner)
- [`old_trash/README.md`](old_trash/README.md) — Archive manifest for superseded snapshots, duplicates, locator stubs, and non-recommended exploratory figures
