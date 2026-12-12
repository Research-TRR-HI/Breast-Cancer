# Paper 1 — Original Dataset Publications Index

This index documents the retrieval status of the six original dataset publications cited in Paper 1 (`manuscript/paper1/v2.2.4/Paper1_Full_Draft_v2.2.4.md`, References 13–21) for submission to *Radiology: Artificial Intelligence* (RSNA).

No dataset archives or mammography images were downloaded. Paywalls and publisher access gates were not bypassed. Copyrighted or access-restricted PDFs are excluded from public GitHub commits.

---

## Summary Table

| # | Dataset | Full Publication Title | Authors & Year | DOI | Official Source URL | Local PDF Filename | Download Status |
|---|---|---|---|---|---|---|---|
| 1 | **RSNA-SMBC** | *Open-source dataset for the RSNA Screening Mammography Cancer Detection Challenge* (*Radiology: Artificial Intelligence* 2026;8(2):e250375) | Trivedi HM, Vazirabad M, Kitamura FC, Chen Y, Frazer H (2026) | `10.1148/ryai.250375` (dataset DOI: `10.1148/dataset.smbc.2024`; PMID: `41563075`) | https://pubs.rsna.org/doi/10.1148/ryai.250375 | `01_RSNA_SMBC_Trivedi_2026_RAI.pdf` | **Obtained (Author-Supplied Personal Copy) & Verified.** Official *Radiology: Artificial Intelligence* PDF (6 pages, 280,171 bytes; personal-use copy). |
| 2 | **NLBS (NL-Breast-Screening)** | *Full Field Digital Mammography Dataset from a Population Screening Program* (*Scientific Data* 2025;12:1479) | Kendall E, Hajishafiezahramini P, Hamilton M, Doyle G, Wadden N, Meruvia-Pastor O (2025) | `10.1038/s41597-025-05866-0` | https://www.nature.com/articles/s41597-025-05866-0 | `02_NLBS_Kendall_2025_SciData.pdf` | **Downloaded & Verified.** Official Nature *Scientific Data* CC BY 4.0 PDF (7 pages, 1,232,628 bytes). |
| 3 | **CMMD** | *An Online Mammography Database with Biopsy Confirmed Types* (*Scientific Data* 2023;10(1):123) | Cai H, Wang J, Dan T, Li J, Fan Z, Yi W, Cui C, Jiang X, Li L (2023) | `10.1038/s41597-023-02025-1` (paired TCIA dataset DOI: `10.7937/tcia.eqde-4b16`) | https://www.nature.com/articles/s41597-023-02025-1 | `03_CMMD_Cai_2023_SciData.pdf` | **Downloaded & Verified.** Official Nature *Scientific Data* CC BY 4.0 PDF (6 pages, 1,451,864 bytes). |
| 4 | **LUMINA** | *LUMINA: A Multi-Vendor Mammography Benchmark with Energy Harmonization Protocol* (*Proc IEEE/CVF Conf Comput Vis Pattern Recognit (CVPR)* 2026) | Pan H, Durak G, Aktas HE, Bejar AM, Tutuncu B, Savas N, Koyuncu C, Ebrahimian S, Kalra MK, Bagci U (2026) | None assigned on CVF Open Access (`arXiv:2603.14644`) | https://openaccess.thecvf.com/content/CVPR2026/papers/Pan_LUMINA_A_Multi-Vendor_Mammography_Benchmark_with_Energy_Harmonization_Protocol_CVPR_2026_paper.pdf | `04_LUMINA_Pan_2026_CVPR2026.pdf` | **Downloaded & Verified.** Official CVF Open Access CVPR 2026 PDF (10 pages, 4,644,978 bytes). |
| 5 | **IMDB** | *The Indian Mammography DataBase (IMDB): A Versioned Open Mammography Resource from a Screening-Naive Indian Population for Artificial Intelligence Research* (*Machine Learning for Biomedical Imaging (MELBA)* 2026:050) | Nagpal OS, Holla V, Chaturvedi K, et al. (2026) | `10.59275/j.melba.2026-bd61` | https://www.melba-journal.org/pdf/2026:050.pdf | `05_IMDB_Nagpal_2026_MELBA.pdf` | **Downloaded & Verified.** Official MELBA Open Access PDF (10 pages, 2,197,188 bytes). Note: `10.59275/j.melba.2026-bd61` is *Machine Learning for Biomedical Imaging (MELBA)*, matching Paper 1 Reference 19. |
| 6 | **MIAS** | *The Mammographic Image Analysis Society digital mammogram database* (*Excerpta Medica International Congress Series* 1994;1069:375–378) | Suckling J, Parker J, Dance DR, Astley S, Hutt I, Boggis CRM, Ricketts I, Stamatakis E, Cerneaz N, Kok SL, Taylor P, Betal D, Savage J (1994) | None for the 1994 printed proceedings chapter (paired MIAS v1.21 dataset DOI: `10.17863/CAM.105113`) | https://doi.org/10.17863/CAM.105113 (dataset landing page; 1994 chapter has no official OA PDF) | Unavailable | **Unavailable (Legacy Printed Proceedings Chapter).** No Crossref article DOI or open-access publisher/repository PDF exists for the 1994 *Excerpta Medica* proceedings chapter; Cambridge Apollo (`10.17863/CAM.105113`) hosts only the dataset archive, which was not downloaded. |

---

## Verification Notes

- All five local PDFs were verified programmatically with PyMuPDF (`fitz`) to confirm valid `%PDF-` headers, readable pages, and matching title/DOI metadata.
- Total obtained: **5 of 6** PDFs (`RSNA-SMBC`, `NLBS`, `CMMD`, `LUMINA`, `IMDB`).
- Unavailable without printed archival scan: **1 of 6** (`MIAS`).
