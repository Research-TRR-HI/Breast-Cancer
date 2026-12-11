# Paper 1 — Quality Control, Scientific Invariance & Rendering Audit (`v2.2.4`)

**Baseline:** `manuscript/paper1/v2.2.3/` *(preserved untouched)* -> **Target:** `manuscript/paper1/v2.2.4/`  
**Submission Portal:** Editorial Manager (`https://www.editorialmanager.com/rad-ai/`)

---

## 1. Scientific Invariance Audit (`v2.2.3 -> v2.2.4`)

Machine-readable verification recorded in `Paper1_Scientific_Value_Diff_v2.2.3_to_v2.2.4.json`:
- **Tables 1–4 (`Manuscript`) & Provenance + Tables S1–S8 (`Supplement`):** **`100%` cell-by-cell identical** between `v2.2.3` and `v2.2.4` (`table_diffs = []`).
- **Introduction & Discussion Numeric Tokens:** **`100%` identical** (`introduction_numeric_tokens_identical = true`, `discussion_numeric_tokens_identical = true`).
- **Results Numeric Tokens:** `0` tokens removed (`results_numeric_tokens_removed = []`). Added tokens reflect exclusively the restored **`resnet50_rsna` false omission rate (`1.21% [4/331]; 95% CI: 0.29%, 2.54%; examination upper bound: 3.47%`)**, matching `reports/paper1/statistical_audit_v2_2_1/stat_audit_v2_2_1.json` and Table S2.
- **Figures & Source Plots:** Reused exact `v2.2.2/v2.2.3` `1200 dpi` (`1199.9976 dpi`) native PNGs unchanged.

---

## 2. Word Limits, Typography & LibreOffice PDF Visual Inspection

| Deliverable | DOCX Size / Status | PDF Pages | Verified Formatting & Content Checks |
|---|---|---|---|
| `Paper1_Manuscript_Anonymized_v2.2.4.docx` | Uniform `11.0-pt Arial` (all paras & 4 Landscape tables) | **28** | Abstract **`244 <= 250`**, Intro **`342 <= 400`**, Methods **`795 <= 800`**, Results **`982 <= 1,000`**, Discussion **`670 <= 800`**, Main **`2,789 <= 3,000`**, SS **`186 <= 255`**, `0` page-number fields. Visually verified `ms_fixed_p25..p28.png`: **0 blank pages**, all 4 Tables + Notes cleanly attached. |
| `Paper1_Full_Title_Page_v2.2.4.docx` | Verified author/ORCID/CRediT/AI/funding/ethics/licenses/Ack | **6** | Superscript `1,†` clean; verbatim RSNA third-party Data-Sharing statement; dedicated unanonymized Acknowledgments; `f85284802d82e756c10f8516c9a00c664d211e81` code revision. |
| `Paper1_Cover_Letter_v2.2.4.docx` | Dual-first-author, prior dataset papers, licenses, AI, EM | **4** | Covers all 6 prior dataset publications; `0` Paper 2 mentions; `[AUTHOR ACTION REQUIRED]` date line marked on p. 1. |
| `Paper1_Figures_v2.2.4.docx` | All 6 `1200-dpi` PNGs + local abbreviations in every legend | **6** | 1 figure + legend per page cleanly. |
| `Paper1_Supplementary_Materials_v2.2.4.docx` | All 9 tables + 6 supp figures w/ local abbreviations | **9** (`<= 12`) | Visually verified `sp_p08..p09.png`; cleanly fits well inside RSNA's `12`-page ceiling. |
| `Paper1_CLAIM_2024_Checklist_v2.2.4.docx` | 44 items updated & blinded | **4** | `0` anonymization leaks. |
| `Paper1_STROBE_Checklist_v2.2.4.docx` | 22 items updated & blinded | **2** | `0` anonymization leaks. |
| `Paper1_STARD_AI_2025_Checklist_v2.2.4.docx` | 30 items updated & blinded (IRB/GLAM external items noted) | **3** | `0` anonymization leaks. |

---

## 3. Double-Blind Anonymization & Separation Checks

- **Personal Identity Anonymization (`PASS`):** Zero hits for `Hasin`, `Tahsin`, `Robbani`, `Ishrak`, both ORCIDs, `Hazipara`, `Rampura`, `Dhaka`, `Bangladesh`, `+8801558216010`, `BRAC`, or `@gmail.com` across all 6 anonymized DOCX files.
- **Part 4 GitHub URL Nuance:** Per Part 4, `https://github.com/Research-TRR-HI/Breast-Cancer (analyses correspond to code revision f85284802d82e756c10f8516c9a00c664d211e81)` appears strictly once in `Materials and Methods` §Statistical Analysis (`TRR-HI` excluded from Acknowledgments, Figures, Supplement, and Checklists; editorial blinding preference flagged in `Paper1_Editorial_and_License_Inquiries_v2.2.4.md`).
- **Zero Paper 2 / AnchorShift (`PASS`):** Zero hits across all 8 `.docx` and Markdown files.
- **ZIP Extraction Verification (`PASS`):** `Paper1_Submission_DOCX_v2.2.4_FINAL.zip` (`8` `.docx` members) extracted cleanly into a temporary directory, all 8 `.docx` files opened cleanly via `python-docx` with `testzip() == None`, SHA-256 = `6e570447fbb240151bd550d2f676c5ecb3decd721639f90c89509b7055638f2c`.
