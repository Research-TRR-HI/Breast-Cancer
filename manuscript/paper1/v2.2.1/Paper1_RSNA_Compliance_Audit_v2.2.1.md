# Paper 1 — RSNA *Radiology: Artificial Intelligence* Compliance Audit (v2.2.1)

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Verification Scope:** Checked directly via `python-docx` XML inspection AND live **LibreOffice Writer PDF rendering (`soffice.com`) + PyMuPDF (`fitz`) page inspection** across all 8 generated `v2.2.1` DOCX files.

| Requirement | Official RSNA Rule | Verified `v2.2.1` DOCX + Rendered PDF Status | Status |
|---|---|---|---|
| **Main Body Word Count (Intro–Disc)** | `<= 3,000` words (`Intro <= 400`, `Methods <= 800`, `Results <= 1,000`, `Disc <= 800`) | **`2,656` words** (`Intro 342`, `Methods 727`, `Results 933`, `Discussion 654`) | **PASS** |
| **Structured Abstract** | `<= 250` words (`Purpose`, `Materials and Methods`, `Results`, `Conclusion`; includes study periods, RSNA `8,339` vs `2,382`, NLBS age) | **`249` words** total in DOCX (including bold subheadings; all 4 headings, `AUROC`, `GMIC`, `NYU`, `CI` expanded) | **PASS** |
| **Summary Statement** | `<= 255` characters, 1–2 sentences, 0 abbreviations, entire statement bold | **`243` characters**, 1 sentence, 0 abbreviations, **100% bold runs verified** | **PASS** |
| **Key Points / Keywords / Abbreviations** | `<= 3` Key Points / `5` Keywords / `<= 10` Abbreviations / concise Running title | **3 Key Points / 5 Keywords / 10 Abbreviations / 48-char running title** | **PASS** |
| **Manuscript Page Numbering** | ***"Do not number the pages of the manuscript file."*** | **ZERO page-number XML fields (`w:fldSimple`/`PAGE`) in `Paper1_Manuscript_Anonymized_v2.2.1.docx`** | **PASS** |
| **Table Typography & Landscape Layout** | Basic `11-pt` font (`Arial`), readable column widths, each table cleanly separated without detached footnotes | **Landscape `11" x 8.5"` (`0.75"` margins -> `9.5"` printable), `10.5-pt Arial` (`w:tblLayout="fixed"`, explicit `w:gridCol`), ZERO mid-word model wraps (`p21–p25`), Table 4 cleanly repeats header across `p24–p25`, ZERO detached `*Note.—*` footnotes** | **PASS** |
| **References & Citation Order** | `<= 35` numbered references; exact metadata | **34 verified references** (adds Obuchowski 1998 #30; distinguishes `Meruvia Pastor O` #12 vs `Meruvia-Pastor O` #15) | **PASS** |
| **Main Figures** | `<= 6` figures (`Paper1_Figures_v2.2.1.docx`) | **6 rendered pages (`p1–p6`)**: Heading + Figure + Caption strictly unified per page (`keep_with_next=True`, `keep_together=True`) | **PASS** |
| **Supplemental Material** | Single `.docx` `<= 12` pages target; clean title without `#` | **11 rendered PDF pages (`<= 12`)**; literal `#` stripped (`0` `#` paragraphs, `0` backticks across all 8 `.docx`); internal script/filename paths removed | **PASS** |
| **Reporting Checklists & Anonymization** | Complete item-by-item CLAIM 2024 (`44`), STROBE (`22`), STARD-AI (`30` mapped); double-blind | All 3 full `.docx` checklists (`3`, `2`, `2` rendered PDF pages) updated for `v2.2.1`; `TRR-HI` / `Hasin` / `python-docx` author metadata = `0` across all anonymized DOCX files | **PASS (confirm author items)** |
| **Cover Letter & Editorial Manager Workflow** | Editorial Manager (`https://www.editorialmanager.com/rad-ai/`), `Build PDF`, `Approve Submission`, sole submission, COI, AI disclosure | Fully updated in `Paper1_Cover_Letter_v2.2.1.docx`; author-dependent confirmations retained as `[AUTHOR CONFIRMATION REQUIRED]` | **AUTHOR INPUT REQUIRED** |
