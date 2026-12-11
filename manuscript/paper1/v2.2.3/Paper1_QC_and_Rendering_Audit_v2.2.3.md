# Paper 1 — Quality Control & Rendering Audit (`v2.2.3`)

**Submission Version:** `v2.2.3` (baseline `v2.2.2` preserved untouched)  
**Verified Editorial Manager Portal:** `https://www.editorialmanager.com/rad-ai/` (RSNA journals transitioned December 8, 2026)

---

## 1. Scientific Invariance vs `v2.2.2` (`difflib` Verification)

- `Paper1_Full_Draft_v2.2.2.md` vs `Paper1_Full_Draft_v2.2.3.md`: **`6` changed diff lines total** — solely the document title (`v2.2.2 -> v2.2.3`), `Materials and Methods` paragraph 1 (operator qualifications & transparent ethics governance), and anonymized `Acknowledgments` (operator qualifications & AI disclosure). Abstract, Introduction, Results, Discussion, all 4 main tables, all 6 figure legends, and all 34 references are **100% identical** to `v2.2.2`.
- `Paper1_Supplementary_Materials_v2.2.2.md` vs `Paper1_Supplementary_Materials_v2.2.3.md`: **`2` changed diff lines total** (`v2.2.2 -> v2.2.3` title header only). All supplementary methods (`S1–S2`), tables (`S1–S8`), and figures (`S1–S6`) are **100% identical**.

---

## 2. Automated Word XML, Typography & Character Verification

- **Word Counts (computed directly on `Paper1_Manuscript_Anonymized_v2.2.3.docx`):**
  - Abstract: **`244`** words (`<= 250`)
  - Introduction: **`342`** words (`<= 400`)
  - Materials and Methods: **`797`** words (`<= 800`)
  - Results: **`970`** words (`<= 1,000`)
  - Discussion: **`670`** words (`<= 800`)
  - Total Main Text (Intro through Discussion): **`2,779`** words (`<= 3,000`)
  - Summary Statement: **`186`** characters (`<= 255`, bold, 0 abbreviations)
- **Typography & Pagination:** Uniform **`11.0-pt Arial`** verified across all paragraphs and all tables in `Paper1_Manuscript_Anonymized_v2.2.3.docx`; `0` page-number fields (`PAGE` absent); empty `core_properties.author`; zero literal `#`, backticks, or unrendered carets on Title Page.
- **Character-by-Character Author & Policy Checks (all `True`):**
  - ORCIDs: `https://orcid.org/0009-0001-8263-217X` (`Tahsin Raihan Robbani`), `https://orcid.org/0009-0003-5249-0427` (`Hasin Ishrak`)
  - Correspondence (sole corresponding author `Tahsin Raihan Robbani`): `tahsinraihanrobbani@gmail.com`, `+8801558216010`, `52 East Hazipara, Rampura, Dhaka-1219, Bangladesh`
  - Affiliation: `Independent Researchers, Dhaka, Bangladesh` (`BRAC` completely absent as research affiliation)
  - Equal contribution footnote & shared 10-role CRediT statement: verified exact wording
  - Funding: `USD 180` (`USD 90` each, `USD 150` initial purchase) verified; `USD 200` planned cap absent
  - COI & AI Disclosure: zero COI + `OpenAI ChatGPT (GPT-6.2)` & `Google Gemini (Hydrogen)` verified in Title Page, Cover Letter, and anonymized Acknowledgments
  - Prohibited ethics phrases (`Approved by BRAC...`, `Exempt from ethical review`, `Ethical approval was waived`, `No ethical approval was required`): **0 occurrences**
  - Strict Paper 2 separation (`Paper 2`, `AnchorShift`): **0 occurrences** across all 8 `.docx` and Markdown files

---

## 3. Double-Blind Anonymization Check

Scanned all six anonymized `.docx` files (`Manuscript_Anonymized`, `Figures`, `Supplementary_Materials`, `CLAIM_2024`, `STROBE`, `STARD_AI_2025`) against `TRR-HI`, `Hasin`, `Tahsin`, `Robbani`, `Ishrak`, both ORCIDs, `Hazipara`, `Rampura`, `Dhaka`, `Bangladesh`, `+8801558216010`, `BRAC`, and `@gmail.com`: **0 leaks (`PASS`)**.

---

## 4. LibreOffice Headless PDF & Visual PNG Inspection

Converted all 8 `.docx` files via `soffice.com --headless --convert-to pdf` and rendered Title Page (`4` pp), Cover Letter (`3` pp), and Manuscript (`27` pp) to PNG (`150 dpi`) for visual inspection:
- **Initial `tp_p01.png` caught & fixed:** Equal-contribution `*` collided across two authors in the same paragraph (`^1,* ... ^1,*`), causing italic bleed on `Hasin Ishrak, BSc^1`; replaced cleanly with superscript dagger `^1,†` and `keep_together=True` on the Corresponding Author block (`tp_fixed_p01.png`, `tp_fixed_p02.png` re-verified clean).
- **Rendered Page Counts:** Manuscript **`27`** pp, Figures **`6`** pp, Supplementary Materials **`11`** pp (`<= 12` pp), Title Page **`4`** pp, Cover Letter **`3`** pp, `CLAIM 2024` **`4`** pp, `STARD-AI 2025` **`3`** pp, `STROBE` **`2`** pp.
- **ZIP Integrity:** `Paper1_Submission_DOCX_v2.2.3_FINAL.zip` (`8` `.docx` members, `testzip() == None`, SHA-256 `74d577781f9f1897c25459bf1a4bc23fb815d1b47f68fbb00533a92b6bb31e6a`).
