# Paper 1 — RSNA Compliance Audit (`v2.2.2`)

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Editorial Manager Portal:** `https://www.editorialmanager.com/rad-ai/` (live RSNA transition verified December 8, 2026)  
**Baseline:** `manuscript/paper1/v2.2.1/` -> **Target:** `manuscript/paper1/v2.2.2/`

---

## 1. Live Word Count & Hard Ceiling Audit (Measured Directly from Rebuilt DOCX XML)

| Requirement | Official RSNA Ceiling | `v2.2.2` Verified Count | Status |
|---|---:|---:|---|
| Structured Abstract (4 headings) | 250 words | **244 words** (`Purpose / Materials and Methods / Results / Conclusion`) | PASS |
| Introduction | 400 words | **342 words** | PASS |
| Materials and Methods | 800 words | **781 words** | PASS |
| Results | 1,000 words | **970 words** | PASS |
| Discussion (concludes in final paragraph) | 800 words | **670 words** (0 table/figure citations) | PASS |
| Total Main Text (Intro through Discussion) | 3,000 words | **2,763 words** | PASS |
| Summary Statement (bold, 1 sentence, 0 abbrev.) | 255 chars | **186 characters** | PASS |
| Key Points | 3 | **3** (non-redundant with Summary Statement) | PASS |
| Abbreviations | 10 | **8** (`AI, AUPRC, AUROC, CI, GMIC, NLBS, NYU, RSNA`) | PASS |
| References (sequential, journal style) | 35 | **34** | PASS |
| Main Figures | 6 | **6** (`Paper1_Figures_v2.2.2.docx` = **6** rendered PDF pages) | PASS |
| Main Tables | 4 | **4** (`Table 1`–`4`, Landscape, 1 page each except 2-page `Table 4` w/ repeated header + attached Note) | PASS |
| Supplementary Materials | 12 pages | **11 pages** (LibreOffice PDF verified: `11 <= 12`) | PASS |

---

## 2. Typography, Pagination, Figure Resolution & Anonymization Checks

- **Uniform 11.0-pt Arial verified in DOCX XML:** Programmatic scan of `Paper1_Manuscript_Anonymized_v2.2.2.docx` confirmed `MS para pts: [11.0]` and `table pts: [11.0]` (no 7–10.5 pt table shrinking).
- **Zero Page Numbers (`PAGE field: False`):** Checked across `word/document.xml` and all headers/footers in `Paper1_Manuscript_Anonymized_v2.2.2.docx`.
- **Table Compliance:** All 4 main tables use Word native tables, Arabic numerals (`1–4`), clean borders, zero merged cells, repeated headers across page breaks, numerators/denominators alongside percentages, and attached notes (verified visually on LibreOffice PNG renders `ms_p23.png`–`ms_p27.png`). Table 4 Panel D (`Jaccard` placed inside `Spec`/`Dis` columns in earlier builds) was retired into Table 4's note so every row conforms strictly to all 7 column headers.
- **Native 1200-DPI Graphs + Editable Vector Sources:** Regenerated all 6 main figures natively from source JSON/CSVs (`manuscript/paper1/v2.2.2/figures/generate_v2_2_2_figures.py`) at `(1199.9976, 1199.9976)` DPI PNG + editable `.svg` vector sources (`Figure_01`–`Figure_06`). All 6 PNGs were inspected visually via `read_file` for zero overlapping labels or clipped axes.
- **Anonymization:** `d.core_properties.author == ''`; Main Manuscript (`Paper1_Manuscript_Anonymized_v2.2.2.docx`), Figures (`Paper1_Figures_v2.2.2.docx`), Supplement, and all 3 Checklists (`CLAIM 2024`, `STROBE`, `STARD-AI 2025`) exclude author names, institutional affiliations, and GitHub ownership; author metadata is isolated strictly to `Paper1_Full_Title_Page_v2.2.2.docx` and `Paper1_Cover_Letter_v2.2.2.docx`.
- **Caveat:** Final Editorial Manager `.pdf` generation inside `https://www.editorialmanager.com/rad-ai/` (`Build PDF` -> `Approve Submission`) and local Microsoft Word Desktop inspection remain to be confirmed by the submitting author (`Paper1_Author_Confirmation_Checklist_v2.2.2.md`); LibreOffice headless (`soffice.com`) served as the local layout verification engine.
