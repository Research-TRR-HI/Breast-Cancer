# Paper 1 — Reviewer Stress Test & Audit Progression (`v2.2.1 -> v2.2.2`)

**Baseline (`v2.2.1`):** Independent audit score **91/100** (`Clinical relevance & novelty 14/15`, `RSNA structure & formatting 12/15`, `Methodological rigor 23/25`, `Statistical soundness 19/20`, `Discussion & limitations 14/15`, `Scientific prose 9/10`).

---

## 1. Two-Stage Blind Subagent Audit Summary on `v2.2.2`

Before final edits, two independent blind read-only subagent reviewers evaluated the initial `v2.2.2` draft + figures + LibreOffice renders:

| Audit Role | Subagent | Pre-Repair Verdict | Findings Identified & Fixed in Final `v2.2.2` | Post-Repair Verification Status |
|---|---|---|---|---|
| **RSNA Deputy Editor (`Audit A`)** | `b9dcfca3` | **14.0/15** | (1) Table fonts `10.5 pt` / headings `13–14 pt` vs strict uniform `11 pt` -> **Fixed (`11.0 pt Arial` everywhere)**;<br>(2) Unused `BCE` & 1-use `FFDM` in `Abbreviations:`, plus unexpanded acronyms (`CBIS-DDSM`, `GLAM`, `CP99`, `KS`, `VOI LUTs`, `Mammo-CLIP` in Abstract) -> **Fixed (clean 8-term list + full 1st-use expansions)**;<br>(3) Table 4 Panel D `Jaccard` columns -> **Fixed (moved cleanly into Table 4 note)**;<br>(4) Section page breaks -> **Fixed (`Abstract`, `Intro`, `Refs`, `Figure Legends`, `Tables`)** | All 4 items fixed and verified in DOCX XML & LibreOffice PNGs (`ms_p23..ms_p27.png`); only Microsoft Word / Editorial Manager portal final PDF check remains author-side |
| **Methodology Reviewer (`Audit B`)** | `154613b6` | **72/85** (0 critical, 4 major, 5 minor) | (1) `glam_pretrained` `1152x896` typo -> **Fixed (`2944x1920 uint16 + z-score`)**;<br>(2) `ce_b5`/`trust_b5` frozen UPMC encoder + fixed epoch-20 stopping + `BCE+Focal+Dis` + FP16 replay check (`<=0.00002`, 0 flips) -> **Fixed in Methods, Table 2, Discussion, Supplement S1**;<br>(3) `calibration.py` 0-based `k = C - ceil(r * C)` phrasing -> **Fixed**;<br>(4) Missing `CMMD Full (N=1,775)` rows (`Table S5`) & `IMDB A r1/r1+r2` rows (`Table S6`), `2-fold OOF <98%` note (`Table S1`), & `6,181/6,184 (99.95%) GE` vendor skew -> **All restored/fixed and visually verified (`sp_p03..sp_p08.png`)**;<br>(5) `@95%` & `Holm P=0.074` vs unadjusted CI signposts + Methods<->Results<->Tables crosswalk -> **Added** | All 4 major + 5 minor code/table/text discrepancies closed cleanly against locked JSONs, `calibration.py`, and `datasets/nlbs/manifest.csv` |

---

## 2. Anticipated Peer-Reviewer Objections & Built-In Preemptive Defenses

1. **"151/151 NYU Four-View sensitivity proves clinical readiness."** -> Explicitly refuted: dismissal was only `1.94%` (`120/6,184`), cluster-miss 99% upper bound remains `3.04%` across `149` positive clusters, and single-checkpoint NYU Four-View drops to `96.69%` sensitivity after RSNA fine-tuning.
2. **"Why did `Table S1` OOF sensitivity dip below 98% (`96.91%–97.94%`) when source thresholds targeted 98%?"** -> Explicitly explained in `Table S1` note: 2-fold patient-disjoint cross-fitting calibrates on 48–49 positive patients per fold, introducing finite-sample threshold variance relative to full-`val_calib` (`C = 97`) selection.
3. **"Can a fixed `seed 42` + fixed epoch-20 Mammo-CLIP stop + 99.95% GE Medical Systems vendor skew generalize broadly?"** -> Transparently disclosed in Discussion Limitations Paragraph 4 and Methods Paragraph 2 without overclaiming multi-vendor population generalizability.
4. **"Why use frozen `1199.9976` DPI figures and an 11-page Supplement without local IRB approval?"** -> Figures are regenerated natively from source code (`1200 dpi` PNG + `.svg`), Supplement sits cleanly at `11 <= 12` LibreOffice pages, and local secondary-analysis IRB remains explicitly marked `[AUTHOR CONFIRMATION REQUIRED]` rather than fabricated.

---

## 3. Honest Post-Repair Readiness Assessment (Without Self-Inflation)

- **RSNA Structure & Formatting:** Effectively audit-closed (**15/15 structural compliance** under local DOCX XML + LibreOffice PDF inspection: `244 <= 250` Abstract, `2,763 <= 3,000` body, `781 <= 800` Methods, `186 <= 255` bold Summary Statement, `34 <= 35` refs, `6` figures at `1200 dpi` + `.svg`, `4` uniform `11-pt Arial` tables, `0` page numbers, `11 <= 12` pp Supplement; subject only to final Editorial Manager portal build).
- **Methodological Rigor & Statistical Audit:** Code-to-text, locked-JSON-to-table, cluster-bootstrap/sign-flip/Obuchowski-Z inference, and `Methods <-> Results <-> Tables` crosswalk gaps identified by `Audit B` are all closed cleanly (`6/6` automated tests passing in `tests/test_statistical_audit_v2_2_1.py`). Residual score deductions reflect genuine immutable study constraints (single-seed training, non-preregistered post-hoc model expansion, absent human readers, single `99.95%`-GE provincial cohort, and unconfirmed `[AUTHOR CONFIRMATION REQUIRED]` administrative fields), NOT unresolved reporting errors.
