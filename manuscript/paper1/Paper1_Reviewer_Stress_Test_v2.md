# Paper 1 — Independent Adversarial Reviewer Stress Test (v2)

**Evaluated Manuscript:** `Paper1_Full_Draft_v2.md` / `Paper1_Manuscript_Anonymized_v2.docx`  
**Reviewer Posture:** Independent hostile review across Scientific, Statistical, and Editorial dimensions. This is an internal quality-control audit, not external peer review.

---

## Review A — Scientific Reviewer

| Issue / Audit Question | Classification | Status & Evidence |
|---|---|---|
| Are the governing thesis and primary screening vs stress-test distinction clear? | **Resolved** | `NL-Breast-Screening` (NLBS, `N=6,184`) is cleanly isolated as the sole external population-screening cohort; CMMD, LUMINA, IMDB, and MIAS are unpooled stress tests. |
| Are dataset names, GMIC expansion, and TRUST authorship accurate? | **Resolved** | Fixed `"NL-Breast-Screening"`, preserved `"Globally-Aware Multiple Instance Classifier"`, fixed TRUST first author to `"Hajishafiezahramini P"`, and separated our `Protocol 1` reproduction from the authors' 20%-target-recalibrated protocol. |
| Was the unsupported `10%` binary dismissal rule removed? | **Resolved** | Removed from Key Points and Discussion; replaced with continuous sensitivity–specificity–dismissal trade-off reporting. |
| Are post-hoc extensions, single-checkpoint fine-tuning, and missing ablations disclosed? | **Resolved** | Disclosed in Methods, Table 2, Discussion, and Table S8 (single seed `42`, no component-by-component TRUST ablations, no leave-one-site-out RSNA splits). |
| Missing lesion-level pathology/density/histology for the `151` NLBS cancers & missing prospective reader study | **Unresolved (Major)** | Not available in locked manifest; explicitly disclosed in Methods ("no prospective radiologist reader study was performed") and Discussion. |

---

## Review B — Statistical Reviewer

| Issue / Audit Question | Classification | Status & Evidence |
|---|---|---|
| Degenerate `[100.00%, 100.00%]` bootstrap CI for NYU (`151/151`) | **Resolved** | Added exact Clopper-Pearson two-sided 95% binomial CI (`97.59%–100.00%`) in Table 3 footnote and Table S2. |
| Missing CIs for Specificity and Overall Dismissal | **Resolved** | Computed 2,000-replicate cluster bootstrap 95% CIs (`split_cluster_id`, `seed=42`) in Table 3 and Table S2. |
| Source-threshold estimation uncertainty unquantified | **Resolved** | Executed zero-cost two-stage nested cluster bootstrap (`stat_audit_v2.json`) resampling `2,382` RSNA patients -> `tau_98*` -> `5,868` NLBS clusters (`ce_b5` `73.51–98.73%`, `gmic` `89.37–99.37%`, `nyu` `96.18–100.00%`). |
| Unadjusted multiplicity across 15 pairwise NLBS contrasts | **Resolved** | Computed Holm-Bonferroni adjusted P values across all 15 pairs (Table S7); explicitly notes `ce_b5` vs `trust_b5` shifts from nominal `P = 0.0078` to Holm `P = 0.074`. |
| Independent external biostatistician sign-off | **Unresolved (Major)** | Internal verification complete (`run_statistical_audit_v2.py`), but independent external biostatistical review remains `[AUTHOR CONFIRMATION REQUIRED]`. |

---

## Review C — Editorial Reviewer (*Radiology: Artificial Intelligence*)

| Issue / Audit Question | Classification | Status & Evidence |
|---|---|---|
| Word, reference, figure, table, and summary-statement limits | **Resolved** | Main text `2,596` <= `3,000` (Intro `363`, Methods `772`, Results `810`, Discussion `651`); Abstract `246` <= `250`; Summary Statement `223` chars <= `255`; Refs `32` <= `35`; Tables `4`; Figures `6`. |
| Submission-format `.docx` layout & checklists | **Resolved** | 11-pt Arial, double-spaced, 1-in margins, left-aligned, page breaks before tables; separate Title Page, Figures, Supplement, Cover Letter, CLAIM 2024, STROBE, STARD-AI 2025 `.docx` files. |
| Local IRB determination, author list/ORCIDs, funding, conflicts, AI tool disclosure details, and 4 truncated `and others` bib entries | **Unresolved (Critical before portal upload)** | Explicitly flagged `[AUTHOR CONFIRMATION REQUIRED]` in Title Page, Cover Letter, Manuscript, and `Paper1_Author_Confirmation_Checklist_v2.md`; never fabricated. |
| Supplementary 12-page pagination check in Microsoft Word | **Unresolved (Minor)** | Must be visually verified upon opening `Paper1_Supplementary_Materials_v2.docx` in Word prior to upload. |

---

## Internal Quality & Readiness Scoring

| Category | Max Points | Awarded | Basis for Deduction / Evaluation |
|---|---:|---:|---|
| Clinical relevance and novelty | 15 | **14** | Clear framing & non-overclaiming boundary; -1 for retrospective-only scope without prospective reader data. |
| RSNA structure and formatting | 15 | **14** | All word/table/figure/checklist limits verified; -1 pending live Word pagination check & author-confirmation fields. |
| Methodological rigor | 25 | **22** | SHA-256 locks, strict unit separation, zero target-label leaks; -3 for single-seed training & uncompleted component ablations. |
| Statistical soundness | 20 | **18** | Cluster CIs, exact binomial CIs, 2-stage nested threshold bootstrap, 15-pair Holm adjustment; -2 pending external biostatistician sign-off. |
| Discussion and limitations | 15 | **15** | Honest limitations, zero safety overclaims, strong prior-literature positioning. |
| Scientific prose | 10 | **10** | Clear, concise, active clinical English free of marketing hype. |
| **Total** | **100** | **93** | **Editorially & statistically ready for author-confirmation completion; NOT 100/100 until `[AUTHOR CONFIRMATION REQUIRED]` items are filled.** |

- **Model Comparison Quality:** **Strong (PASS)** — Isolates source-frozen operating points across 6 primary + 4 expanded configurations, separates ranking from calibration shift, and quantifies missed-cancer overlap without false causal-ablation claims.
- **Hallucination Pass/Fail Gate:** **PASS** — Zero invented metrics, zero fabricated ethics approvals, zero fabricated reader studies, and zero unverified DOIs. Every number traces directly to Tier 1 locked JSONs/CSVs or `stat_audit_v2.json`.
