# Paper 1 — Independent Adversarial Reviewer Stress Test (v2.2)

**Evaluated Package:** `manuscript/paper1/v2.2/` (`Paper1_Submission_DOCX_v2.2_FINAL.zip` + `scripts/run_statistical_audit_v2_2.py`)  
**Audit Process:** Two full independent blind post-revision audit passes (`133a8697`) covering scientific/statistical accuracy, Tier 1 numerical parity, DOCX XML structure, and RSNA compliance, separated by targeted repairs.
- **Pass 1 Independent Audit (`89/100`):** Verified clean statistical architecture and Tier 1 numerical parity, while catching 1 Critical defect (DOCX table `*` markers stripped + literal `\*` footnotes), 2 Major defects (unexpanded Abstract/table abbreviations + citation `(12)` before `(11)`), and 4 Minor defects (Figure 1A arrow crossing callout, thin Abstract word buffer / `59`-char running title, `7.2` vs `7.0` pt audit typo, and LUMINA `1,285/1,824` provenance note).
- **Pass 2 Post-Repair Audit (`97/100` independent auditor rubric; `96/100` Part 14 rubric):** Confirmed **all 7 Pass 1 defects resolved cleanly with zero regressions**.

---

## Review A — Scientific & Clinical Auditor
- **Cluster-Correlated Inference Fixed:** Naive examination-level McNemar and naive KS `P` values were completely removed and replaced by paired `split_cluster_id` cluster bootstrap CIs across every endpoint, exact within-cluster sign-flip randomization (`149` clusters), cluster-adjusted paired `Z` tests (`DEFF = 1.016–1.124`, `50,000`-perm verification), Holm-Bonferroni per `15`-pair family, `149`-cluster sensitivity (`all-retained` rule), and purely descriptive KS `D` statistics.
- **Endpoint Separation & NLBS Hierarchy:** `ΔAUROC`, `ΔSensitivity`, `ΔSpecificity`, and `ΔDismissal` are strictly separated in text, Table 4, and Table S7. NLBS linkage (`26,988` images -> `5,997` folders / `6,430` subdirs -> `6,359` studies -> `6,184` 4-view [`26,157` associated / `24,736` canonical]; `151` cancers / `149` clusters; `4,557` normal + `1,476` FP recalls) and LUMINA (`1,285` evaluated of `1,824` raw images) match manifests identically.
- **Unresolved Scope Limits (Cannot Fix Without New Data/Compute):** Retrospective design with no prospective radiologist reader study, single RSNA seed (`seed=42`), single NYU checkpoint vs 100-model ensemble, and compute-frozen component ablations remain openly disclosed.

## Review B — Editorial & DOCX Auditor
- **RSNA Compliance Verified on `.docx`:** Summary Statement **`243` chars** (`<= 255`, 100% bold, 0 abbrev), Abstract **`242` words** (`<= 250` under whitespace, slash, and en-dash splitters), Intro **`342`**, Methods **`792`** (`<= 800` under all splitters), Results **`947`**, Discussion **`604`**, Intro–Disc **`2,685`** (`<= 3,000`), Running Title **`48` chars**, **`33` sequential refs**, **`4` tables** (`w:tblHeader`, `w:cantSplit`, intact `*`/`†` footnotes, `0` raw `\*`), **`6` figures** (simplified Figure 1 at `600 dpi`), **`Arial` everywhere (`Courier = 0`, `backticks = 0`)**, `author=''` on anonymized `.docx` files.
- **Live Microsoft Word Check Pending:** Microsoft Word / LibreOffice is absent locally, so visual check of Table 4 wrap and `<= 12`-page Supplement pagination remains an author check.

---

## Version Comparison & Part 14 Rubric Score

| Version | Clinical & Novelty (15) | RSNA Format (15) | Method Rigor (25) | Statistical Soundness (20) | Discussion & Limits (15) | Prose (10) | **Part 14 Total (100)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Antigravity v1** *(user ref: 82)* | — | — | — | — | — | — | **82** |
| **GPT** *(user ref: 80)* | — | — | — | — | — | — | **80** |
| **Gemini** *(user ref: 24)* | — | — | — | — | — | — | **24** |
| **Antigravity v2** *(user ref: 86)* | — | — | — | — | — | — | **86** |
| **Antigravity v2.1** *(user ref: 88)* | — | — | — | — | — | — | **88** |
| **Antigravity v2.2** | **14** | **14** | **24** | **19** | **15** | **10** | **96** |

*(Independent Pass 2 blind auditor score under its internal rubric: **97/100**.)*

### Remaining Deductions (`-4` Points)
- **-1 (`14/15` Clinical/Novelty):** No prospective radiologist workflow/reader evaluation.
- **-1 (`14/15` RSNA Formatting):** Human `[AUTHOR CONFIRMATION REQUIRED]` fields and live Microsoft Word `<= 12`-page Supplement pagination check pending.
- **-1 (`24/25` Methodological Rigor):** Single training seed (`42`) and uncompleted component ablations under compute freeze.
- **-1 (`19/20` Statistical Soundness):** Independent external biostatistician sign-off pending.

### Five-Axis Readiness Assessment
- **Editorial Readiness:** **High (Ready)** — RSNA limits, uniform Arial typography, scrubbed metadata, bold Summary Statement, sequential refs, intact table footnotes, simplified Figure 1, and full item-by-item CLAIM/STROBE/STARD-AI checklists verified.
- **Statistical Readiness:** **High (Ready)** — Cluster-aware 15-pair inference (`B=2,000`, `50,000`-perm verified, Holm-adjusted), `149`-cluster retention sensitivity, descriptive KS `D`, and `5/5` automated tests verified (`stat_audit_v2_2.json`).
- **Author Confirmation Readiness:** **Pending (12 items)** — Requires co-author details/ORCIDs, local IRB, funding, COI, AI-writing disclosure, and Word pagination verification.
- **External Review Readiness:** **Ready** — Prepared for independent external clinical and biostatistical pre-submission review.
- **Journal Submission Readiness:** **Conditioned on Author Confirmations** — Ready for RSNA Editorial Manager upload *immediately after* replacing `[AUTHOR CONFIRMATION REQUIRED]` placeholders and checking the Supplement `<= 12`-page count in Word.
- **Model Comparison Quality:** **Strong (PASS)** | **Hallucination Gate:** **PASS**
