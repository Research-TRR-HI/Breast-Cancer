# Paper 1 — Confirmed Author Information & Submission Declarations (`v2.2.4`)

**Manuscript Title:** External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort  
**Short Running Title:** Source-Calibrated Mammography AI External Triage  
**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Submission Portal:** Editorial Manager (`https://www.editorialmanager.com/rad-ai/`)  
**Code Repository & Verified Revision:** `https://github.com/Research-TRR-HI/Breast-Cancer` (`f85284802d82e756c10f8516c9a00c664d211e81`)

---

## 1. Author Roster, Awarded Degrees, Affiliation & ORCID iDs

1. **Tahsin Raihan Robbani, BSc** *(Corresponding Author, Equal First Author)* — Awarded BSc in Computer Science and Engineering; Independent Researcher, Dhaka, Bangladesh; ORCID: `https://orcid.org/0009-0001-8263-217X`; Email: `tahsinraihanrobbani@gmail.com`; Telephone: `+8801558216010`; Correspondence: `52 East Hazipara, Rampura, Dhaka-1219, Bangladesh`.
2. **Hasin Ishrak, BSc** *(Equal First Author)* — Awarded BSc in Computer Science and Engineering; Independent Researcher, Dhaka, Bangladesh; ORCID: `https://orcid.org/0009-0003-5249-0427`; Email: `hasinishrak2015@gmail.com`.

**Equal Contribution Footnote:** `Tahsin Raihan Robbani and Hasin Ishrak contributed equally to this work.`  
**Dual-First-Author Explanation (Cover Letter):** `Tahsin Raihan Robbani and Hasin Ishrak contributed equally to this work through complementary responsibilities in research conceptualization, methodology, computational development, experimental investigation, statistical analysis, validation, interpretation of findings, visualization, and manuscript preparation. Both authors participated substantially in the research and accept joint accountability for the final publication.`

---

## 2. CRediT Contributions & Operator/Analyst Qualifications

- **CRediT Roles (Shared Equally):** Conceptualization, Methodology, Software, Data curation, Formal analysis, Investigation, Validation, Visualization, Writing – original draft, Writing – review and editing. *(No Funding acquisition, Supervision, Project administration, or Resources assigned.)*
- **Pipeline Operators & Statistical Analysts:** Both authors (BSc in Computer Science and Engineering; `2 years` Python/ML experience; university coursework in statistics) personally ran/monitored all Modal training & inference jobs and executed/interpreted all statistical analyses. **No external or independent biostatistician participated.**

---

## 3. Funding, Conflicts & AI Disclosure

- **Funding:** No external grant or institutional funding. Actual cloud expenditure totaled **USD 180** (after an initial USD 150 credit purchase), personally funded equally by Tahsin (USD 90) and Hasin (USD 90) via purchased Modal credits; Modal provided cloud infrastructure only.
- **Conflicts of Interest:** The authors declare no relevant financial or nonfinancial conflicts of interest.
- **AI Disclosure:** OpenAI ChatGPT (GPT-6.2; November–December 2026) assisted with literature research, methodology discussions, interpretation of results, manuscript drafting, language refinement, and journal formatting; Google Gemini (Hydrogen; November–December 2026) assisted with software debugging and testing. Both authors reviewed and verified the final work and retain full accountability.

---

## 4. Data and Code Availability (Verbatim RSNA + Exact Verified Licenses)

> *"Data analyzed during the study were provided by a third party. Requests for data should be directed to the provider indicated in the Acknowledgments."*

- All datasets were accessed from official sources; zero original patient data collected; original mammograms and restricted pretrained/RSNA-trained weights are **not redistributed** (including no promise to redistribute individual-level prediction files).
- **Verified Dataset Licenses:** RSNA-SMBC (non-commercial research use under RSNA/Kaggle DUA; redistribution prohibited); NL-Breast-Screening (`CC BY 4.0`); CMMD (`CC BY 4.0` + TCIA policy & citation); LUMINA (`CC BY-NC 4.0` non-commercial); IMDB (IBIA Open Access under DBT Biotech-PRIDE/FeED; unrestricted redistribution unestablished); MIAS v1.21 (`CC BY 2.0 UK`).
- **Verified Upstream Model Licenses:** NYU GMIC & NYU Four-View (`AGPL-3.0`); NYU GLAM (proprietary NYU non-commercial research-only prohibiting modification/redistribution; PyTorch 2.x runtime compatibility patch disclosed for rights-holder clarification); Shen End2End & Mammo-CLIP (`CC BY-NC-SA 4.0`); DINOv2 (`Apache-2.0`); TorchVision ResNet-50 (`BSD-3-Clause`). Authors' RSNA-trained weights remain subject to RSNA DUA + upstream licenses and are not redistributed.
- **Code & Derived Outputs:** Public source code at `https://github.com/Research-TRR-HI/Breast-Cancer` (revision `f85284802d82e756c10f8516c9a00c664d211e81`); aggregate derived results, statistical summaries, and figures shareable subject to applicable restrictions.

---

## 5. Ethics, Unanonymized Acknowledgments & Prior Dataset Publications

- **Ethics:** Original releases documented oversight (RSNA-SMBC de-identified via MIRA; NLBS HREB `2025.020` consent waiver; CMMD institutional review & de-identification; LUMINA pathology-confirmed archival release; IMDB AIIMS IEC `AIIMSA1985/06.08.2024` consent waiver; MIAS anonymized UK film archive). Authors obtained **no separate local ethics approval, exemption, or waiver**.
- **Unanonymized Acknowledgments (Full Title Page):** Explicitly credits all six dataset providers/repositories & citations, upstream model creators, and commercially procured Modal cloud-computing infrastructure (zero BRAC University reference).
- **Prior Dataset Publications & Sole Submission:** Original source cohorts are previously published and cited; this manuscript presents a distinct secondary computational evaluation without prior formal publication, formal preprint, conference presentation, or simultaneous submission.
