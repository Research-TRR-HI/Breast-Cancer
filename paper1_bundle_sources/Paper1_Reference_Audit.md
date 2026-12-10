# Paper 1 — Bibliographic Verification & Reference Audit

**Target Journal:** *Radiology: Artificial Intelligence* (RSNA) — Original Research  
**Reference Ceiling:** 35 references maximum  
**Active Primary Candidates:** 32 (leaving 3 slots of headroom below the 35-reference limit)  
**Reserve Candidates:** 8 (commented out in [paper1_references.bib](file:///d:/Breast%20Cancer%20Research/paper1_bundle_sources/paper1_references.bib))

---

## 1. Novelty Boundary & Positioning Statement

Paper 1 **MUST NOT** claim novelty for:
- Mammography AI external validation in general (e.g., Graham-Knight et al., 2025);
- Multi-model mammography benchmarking (e.g., Rothwell et al., 2026; Chłędowski et al., 2025; Gabbualoy et al., 2026);
- Calibration-population mismatch or acquisition-shift sensitivity in mammography AI (e.g., Schurz et al., 2025; Lotter et al., 2025);
- High-sensitivity AI-based dismissal or low-risk triage as a concept (e.g., Dembrower et al., 2020; Tourasse et al., 2026; Rothwell et al., 2026);
- Unsupervised Prediction Alignment (`UPA`; Roschewitz et al., 2023) or domain generalization (`DG`) generally.

**Defensible Scientific Angle:**  
The specific evaluation of **source-only RSNA threshold selection** (frozen 98%-sensitivity operating points calibrated without target labels) transferred unchanged to an **external Canadian population-screening cohort (`NLBS`)**, with paired multi-model comparison across **cancer sensitivity, missed cancers, specificity (correct non-cancer dismissal), and overall dismissal rate**, contrasted against secondary diagnostic and legacy-film cohorts (`CMMD`, `LUMINA`, `IMDB`, `MIAS`).

---

## 2. Primary References (32 Active Candidates)

### A. Clinical Screening Burden (1)
| Key | Authors (Year) | Venue | Vol/Pages/ID | DOI / Link | Status |
|---|---|---|---|---|---|
| `Bray2024GLOBOCAN` | Bray et al. (2024) | *CA Cancer J. Clin.* | 74(3):229–263 | `10.3322/caac.21834` | Verified |

### B. Closest Competing Studies & Screening Triage (6)
| Key | Authors (Year) | Venue | Vol/Pages/ID | DOI / Link | Role / Notes |
|---|---|---|---|---|---|
| `Dembrower2020Triaging` | Dembrower et al. (2020) | *Lancet Digit. Health* | 2(9):e468–e474 | `10.1016/S2589-7500(20)30185-0` | Landmark retrospective AI dismissal simulation |
| `Gommers2026MASAI` | Gommers et al. (2026) | *The Lancet* | 407(10527):505–514 | `10.1016/S0140-6736(25)02464-X` | Mature MASAI RCT results (interval cancers, sensitivity, specificity) |
| `GrahamKnight2025External` | Graham-Knight et al. (2025) | *Radiol. Artif. Intell.* | 7(3):e240287 | `10.1148/ryai.240287` | External Canadian screening evaluation (BC Cancer, 136,700 exams) |
| `Tourasse2026SafetyNet` | Tourasse et al. (2026) | *Radiol. Artif. Intell.* | 8(4):e250989 | `10.1148/ryai.250989` | *AI in Brief*; closest clinical motivation (safety-net reader in France) |
| `Bernstein2026Automation` | Bernstein et al. (2026) | *PLOS Digit. Health* | 5(2):e0001231 | `10.1371/journal.pdig.0001231` | Statistical risk-benefit framework for AI automation |
| `Rothwell2026EightModels` | Rothwell et al. (2026) | *Eur. Radiol.* | Online Nov 2026 | `10.1007/s00330-026-12997-4` | **Closest multi-model competitor:** 8 commercial models, 22,778 UK exams, low-suspicion triage |

### C. Domain Shift, Calibration Mismatch & Threshold Transportability (4)
| Key | Authors (Year) | Venue | Vol/Pages/ID | DOI / Link | Role / Notes |
|---|---|---|---|---|---|
| `Schurz2025Mismatch` | Schurz et al. (2025) | *npj Digit. Med.* | 8:259 | `10.1038/s41746-025-01623-0` | **Direct precedent** for calibration-population mismatch (VAIB study) |
| `Lotter2025Acquisition` | Lotter et al. (2025) | *Radiol. Artif. Intell.* | 7(6):e240861 | `10.1148/ryai.240861` | Acquisition-parameter impact on AI vs radiologists |
| `Roschewitz2023UPA` | Roschewitz et al. (2023) | *Nat. Commun.* | 14:6608 | `10.1038/s41467-023-42396-y` | Unsupervised Prediction Alignment (UPA) under acquisition shift |
| `Shafie2026TRUST` | Shafie et al. (2026) | *arXiv preprint* | `arXiv:2609.00300` | `https://arxiv.org/abs/2609.00300` | **Preprint only** (no journal DOI); TRUST method evaluated in Paper 1 |

### D. Multi-Model & Cross-Sensor Benchmarks (2)
| Key | Authors (Year) | Venue | Vol/Pages/ID | DOI / Link | Role / Notes |
|---|---|---|---|---|---|
| `Chledowski2025MetaRepo` | Chłędowski et al. (2025) | *Stud. Health Technol. Inform.* | 329:1884–1885 | `10.3233/SHTI251263` | Meta-repository of 5 open-source mammography models across 7 datasets |
| `Gabbualoy2026CrossSensor` | Gabbualoy et al. (2026) | *Sensors* | 26(12):3911 | `10.3390/s26123911` | Four-country, five-backbone cross-sensor benchmark |

### E. Reporting Standards (2)
| Key | Authors (Year) | Venue | Vol/Pages/ID | DOI / Link | Status |
|---|---|---|---|---|---|
| `Tejani2024CLAIM` | Tejani et al. (2024) | *Radiol. Artif. Intell.* | 6(4):e240300 | `10.1148/ryai.240300` | Verified |
| `Sounderajah2025STARDAI` | Sounderajah et al. (2025) | *Nat. Med.* | 31(10):3283–3289 | `10.1038/s41591-025-03953-8` | Verified |

### F. Dataset Citations (8 — covering all 6 dataset families)
| Key | Dataset | Authors / Org (Year) | Venue / Repository | DOI / Link | Status |
|---|---|---|---|---|---|
| `Trivedi2026RSNA` | RSNA-SMBC (paper) | Trivedi et al. (2026) | *Radiol. Artif. Intell.* 8(2):e250375 | `10.1148/ryai.250375` | Verified |
| `RSNA2024Dataset` | RSNA-SMBC (data) | RSNA (2024) | Dataset repository | `10.1148/dataset.smbc.2024` | Verified |
| `Kendall2025NLBS` | NLBS | Kendall et al. (2025) | *Sci. Data* 12:1479 | `10.1038/s41597-025-05866-0` | Verified |
| `Cui2021CMMD` | CMMD | Cui et al. (2021) | TCIA | `10.7937/tcia.eqde-4b16` | Verified |
| `Pan2026LUMINA` | LUMINA | Pan et al. (2026) | CVPR 2026 | CVF Open Access URL | **DOI: UNVERIFIED** |
| `Nagpal2026IMDB` | IMDB | Nagpal et al. / Rangarajan (2026) | *MELBA* | `10.59275/j.melba.2026-bd61` | Verified |
| `MIAS2024Apollo` | MIAS v1.21 (data) | Suckling et al. | Cambridge Apollo | `10.17863/CAM.105113` | Verified |
| `Suckling1994MIAS` | MIAS (paper) | Suckling et al. (1994) | *Excerpta Medica ICS* 1069:375–378 | — | Verified (pre-DOI) |

### G. Model Architecture Citations (7)
| Key | Model / Backbone | Authors (Year) | Venue | Vol/Pages | DOI / Link |
|---|---|---|---|---|---|
| `Ghosh2024MammoCLIP` | Mammo-CLIP (EffNet-B5) | Ghosh et al. (2024) | MICCAI 2024 (*LNCS*) | 15012:632–642 | `10.1007/978-3-031-72390-2_59` |
| `Shen2021GMIC` | GMIC | Shen et al. (2021) | *Med. Image Anal.* | 68:101908 | `10.1016/j.media.2020.101908` |
| `Wu2020NYU` | NYU Four-View | Wu et al. (2020) | *IEEE Trans. Med. Imaging* | 39(4):1184–1194 | `10.1109/TMI.2019.2945514` |
| `Liu2021GLAM` | GLAM | Liu et al. (2021) | MIDL 2021 (*PMLR*) | 143:451–472 | **DOI: UNVERIFIED** (PMLR URL) |
| `Shen2019End2End` | Shen End2End | Shen et al. (2019) | *Sci. Rep.* | 9:12495 | `10.1038/s41598-019-48995-4` |
| `Oquab2024DINOv2` | DINOv2 | Oquab et al. (2024) | *TMLR* / arXiv:2304.07193 | — | `https://arxiv.org/abs/2304.07193` |
| `He2016ResNet` | ResNet-50 | He et al. (2016) | CVPR 2016 | pp. 770–778 | `10.1109/CVPR.2016.90` |

### H. Statistical Methodology (2)
| Key | Authors (Year) | Venue | Vol/Pages | DOI | Status |
|---|---|---|---|---|---|
| `DeLong1988ROC` | DeLong et al. (1988) | *Biometrics* | 44(3):837–845 | `10.2307/2531595` | Verified |
| `Clopper1934Binomial` | Clopper & Pearson (1934) | *Biometrika* | 26(4):404–413 | `10.1093/biomet/26.4.404` | Verified |

---

## 3. Reserve References (8 Commented-Out Candidates)

1. `McKinney2020Nature` (*Nature* 2020, `10.1038/s41586-019-1799-6`) — landmark UK/US screening AI study.
2. `Lang2023MASAI` (*Lancet Oncol.* 2023, `10.1016/S1470-2045(23)00298-X`) — early MASAI safety analysis (superseded in primary list by `Gommers2026MASAI`).
3. `Martiniussen2025Norway` (*Radiol. Artif. Intell.* 2025, `10.1148/ryai.240039`) — two-model screening comparison in BreastScreen Norway.
4. `Chang2026AISTREAM` (*Radiol. Artif. Intell.* 2026, `10.1148/ryai.250281`) — AI-STREAM missed-cancer analysis.
5. `Moshina2026DBT` (*Radiol. Artif. Intell.* 2026, `10.1148/ryai.250988`) — DBT screening workflow with/without priors.
6. `Milch2025Evidence` (*Radiol. Artif. Intell.* 2025, `10.1148/ryai.250152`) — editorial on evidence needed for AI mammography screening.
7. `Yao2026TriagePartner` (*Radiol. Artif. Intell.* 2026, `10.1148/ryai.260493`) — editorial on AI as a triage partner.
8. `Kendall2025NLBS_FRDR` (`10.20383/103.01349`) — FRDR dataset record complementing `Kendall2025NLBS`.

---

## 4. Explicit `UNVERIFIED` Metadata Fields

1. **`Shafie2026TRUST`**: Verified as `arXiv:2609.00300` (2026 preprint, authors Parham Shafie, Matthew Hamilton, Edward Kendall, Gregory Doyle, Oscar Meruvia Pastor). Journal/conference DOI: `UNVERIFIED` (not published in a peer-reviewed journal; cite strictly as preprint).
2. **`Pan2026LUMINA`**: Verified as CVPR 2026 paper with CVF Open Access URL. Proceedings DOI & page numbers: `UNVERIFIED` (omitted from `.bib`).
3. **`Liu2021GLAM`**: Verified as MIDL 2021 (*PMLR* 143:451–472). Proceedings DOI: `UNVERIFIED` (omitted from `.bib`).
4. **`Oquab2024DINOv2`**: Verified as *TMLR* (Jan 2024) and `arXiv:2304.07193`. Specific *TMLR* DOI/page range: `UNVERIFIED` (URL points to `arxiv.org/abs/2304.07193`).
5. **`Kendall2025NLBS` / `Schurz2025Mismatch` / `Roschewitz2023UPA` / `Pan2026LUMINA` / `Nagpal2026IMDB`**: Full co-author lists beyond the verified first/senior authors are represented with `and others` where complete middle-author lists were truncated in search summaries (`UNVERIFIED` full co-author strings should be pulled from the publisher XML/RIS prior to final RSNA submission).
6. **`Rothwell2026EightModels`**: Published online November 2026 (`10.1007/s00330-026-12997-4`); print volume/issue/page numbers: `UNVERIFIED` (online-first article).
7. **`MIAS2024Apollo`**: Repository release year: `UNVERIFIED` (omitted from `.bib`).
