# Paper 1 — Revision Change Log & Cross-Examination Matrix (v2)

## 1. Internal Comparison Matrix: Antigravity v1 vs. GPT Package

| Section | Antigravity v1 | GPT Package | Winner | Decision for v2 |
|---|---|---|---|---|
| **Title & Governing Thesis** | Descriptive RSNA title + governing thesis preserved | Same title; dry summary statement | **Tie** | Keep descriptive RSNA title; tighten Summary Statement to 223 chars without 10% pass/fail |
| **Dataset Naming & Demographics** | Used erroneous "Northern Lights Breast Screening"; omitted age ranges | Correctly noted RSNA/NLBS age ranges, but still wrote "Northern Lights" | **Hybrid** | Fix to **NL-Breast-Screening (NLBS)** (Kendall et al. 2025); add verified RSNA & NLBS ages/dates from `datasets/` |
| **GMIC & TRUST Provenance** | Correct GMIC expansion; `Shafie` surname | Wrong GMIC expansion; `Shafie` surname; clear 20%-label distinction | **Antigravity + fix** | Keep **Globally-Aware Multiple Instance Classifier (GMIC)**; fix TRUST first author to **Hajishafiezahramini P** |
| **Ethics & Reader Disclosure** | Brief placeholder | Explicit separation of dataset ethics vs secondary IRB; explicit "no radiologist reader study" | **GPT** | Adopt explicit separation (NLBS HREB `#2025.020` waiver vs `[AUTHOR CONFIRMATION REQUIRED]` + no reader study) |
| **Statistical Methods & CIs** | Conditional cluster CIs; nominal McNemar only | Clear conditional CI caveat; still unadjusted P values & missing S2/S6 arrays | **Antigravity v2 upgrade** | Keep v1 backbone + execute **exact binomial CIs**, **Specificity/Dismissal CIs**, **2-stage nested threshold bootstrap**, and **15-pair Holm correction** |
| **Results & Ablation Framing** | Complete JSON numbers; all secondary cohorts | Exceeded word limits slightly in places; incomplete S2/S6 arrays | **Antigravity** | Preserve Antigravity v1 completeness + incorporate exact CIs & Holm P values |
| **Discussion & Limitations** | 651–689 words, crisp clinical framing | Good plain English, slightly verbose | **Antigravity** | Preserve Antigravity v1 structure; remove arbitrary 10% threshold; expand threshold-uncertainty & Holm takeaways |
| **References** | 29 verified refs | 30 verified refs (added STROBE & Bernstein) | **GPT + fix** | Use 32 verified refs (adds STROBE, Bernstein, UPA) with corrected TRUST authorship |
| **Figures** | Clean 300-dpi repo PNGs (`generate_figures.py`), zero overlap | 1200-dpi PNGs with text/box overflow (Fig 1) and label overlap (Fig 2) | **Antigravity** | Keep all 6 canonical Antigravity figures; update legend text (`NL-Breast-Screening`) |
| **Supplementary Materials** | Complete tables S1–S7 | Missing S2 full/cluster arrays & missing 14 of 15 S6 pairs | **Antigravity** | Preserve Antigravity completeness + add exact nested bootstrap (S2) & full 15-pair Holm table (S7) |

---

## 2. Section-by-Section Change Log (`v1` -> `v2`)

| Original Section | Proposed Change | Reason | Supporting Evidence | Priority |
|---|---|---|---|---|
| **Title Page / Text / Legends** | Replace `"Northern Lights Breast Screening"` with `"NL-Breast-Screening"` | Matches official *Scientific Data* publication name | Kendall et al. 2025 (`10.1038/s41597-025-05866-0`) | **Critical** |
| **Key Points & Discussion** | Remove binary `10%` dismissal threshold (`>10%` / `<10%`) | Not prespecified in `protocol_v1.md`; avoid artificial pass/fail | `studies/paper1/protocol_v1.md` | **Critical** |
| **Materials & Methods (Datasets)** | Add verified RSNA dates/ages & NLBS 4-view ages (`6,030/6,184`), `175` incomplete-view exclusions, and NLBS HREB `#2025.020` vs `[AUTHOR CONFIRMATION REQUIRED]` + no reader study | Prevents fabricated local ethics and missing cohort demographics | `datasets/rsna/manifest.csv`; `datasets/nlbs/exam_manifest.csv`; Kendall et al. 2025 | **Critical** |
| **Table 3 & Results** | Add exact Clopper-Pearson 95% CI for NYU (`97.59%–100.00%`), conditional 95% CIs for Specificity & Overall Dismissal, and 2-stage nested bootstrap results | Fixes degenerate `100.00%–100.00%` CI and quantifies source-threshold variance | `stat_audit_v2.json` (`run_statistical_audit_v2.py`) | **Critical** |
| **Table 4, Results, Table S7** | Add Holm-Bonferroni adjusted P values across 15 primary NLBS pairs (`ce_b5` vs `trust_b5` `P = 0.074`) | Addresses Stage 7 multiplicity requirement honestly | `stat_audit_v2.json` | **Major** |
| **References (#12)** | Update TRUST first author to `Hajishafiezahramini P` and add STROBE (#31), Bernstein (#32) | Correct arXiv metadata & reporting compliance | `arXiv:2609.00300`; `paper1_references.bib` | **Major** |
| **Word Format (`.docx`)** | Apply 11-pt Arial, double-spacing, 1-inch margins, left-aligned, separate page per Table, plus separate `CLAIM 2024` & `STROBE` checklists | Strict RSNA *Radiology: AI* submission compliance | `pubs.rsna.org/page/ai/author-instructions` | **Major** |
