# Paper 1 — RSNA *Radiology: Artificial Intelligence* Compliance Audit (v2.2)

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Verification Scope:** Checked directly against `Paper1_Manuscript_Anonymized_v2.2.docx` and sibling v2.2 DOCX files.

| Requirement | Official RSNA Rule | Verified `v2.2` DOCX Status | Status |
|---|---|---|---|
| **Main Body Word Count (Intro–Disc)** | `<= 3,000` words | **`2,685` words** (`Intro 342`, `Methods 792`, `Results 947`, `Discussion 604`) | **PASS** |
| **Structured Abstract** | `<= 250` words (`Purpose`, `Materials and Methods`, `Results`, `Conclusion`) | **`242` words** in `.docx` (all 4 headings, all abbreviations expanded) | **PASS** |
| **Summary Statement** | `<= 255` characters, 1–2 sentences, 0 abbreviations, entire statement bold | **`243` characters**, 1 sentence, 0 abbreviations, **100% bold runs verified** | **PASS** |
| **Key Points / Keywords / Abbreviations** | `<= 3` Key Points / `5` Keywords / `<= 10` Abbreviations / Running title | **3 Key Points / 5 Keywords / 10 Abbreviations / 48-char running title** | **PASS** |
| **References** | `<= 35` numbered references | **33 verified references** | **PASS** |
| **Main Figures / Tables** | `<= 6` figures / `<= 4` tables (each table on separate page) | **6 clean figures (simplified Fig 1) / 4 tables** (`4` page breaks; `w:tblHeader` + `w:cantSplit` verified) | **PASS** |
| **Uniform Typography & Anonymization** | `11-pt Arial`, double-spaced (`2.0`), 1-in margins, left-aligned, scrubbed metadata, page numbers | Verified via XML inspector: **`Courier New = 0`**, **`backticks = 0`**, **`author = ''`**, `Arial`, `ls = 2.0`, footer `PAGE` fields | **PASS** |
| **Supplemental Material** | Single `.docx` `<= 12` pages target | Compact `7.0-pt` tables + `4.1-in` embedded figures (`Paper1_Supplementary_Materials_v2.2.docx`; no local Word/LibreOffice renderer) | **VERIFY 12-PAGE PAGINATION IN WORD** |
| **Reporting Checklists** | Complete item-by-item CLAIM 2024 (`44`), STROBE (`22`), STARD-AI (`30` mapped) | All 3 full `.docx` checklists updated for `v2.2` | **PASS (confirm author items)** |
| **Author Confirmations & AI Disclosure** | Local IRB, authors, ORCIDs, CRediT, funding, COI, AI disclosure | Explicitly marked `[AUTHOR CONFIRMATION REQUIRED]` | **AUTHOR INPUT REQUIRED** |
