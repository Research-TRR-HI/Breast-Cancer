# **Paper 1 — Master Reference Architecture for RSNA Radiology: Artificial Intelligence**

**Target journal:** *Radiology: Artificial Intelligence* — Original Research\
**Reference ceiling:** 35 in the submitted manuscript\
**Research date:** 27 November 2026

### **Governing thesis**

**Beyond Cancer Detection: Can Mammography AI Reliably Dismiss Non-Cancer Examinations in Unseen Hospitals?**

The bibliography will support your updated thesis, rather than the older framing of a generic model comparison.

For the journal submission, I will retain your specified manuscript title:

*External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort.*

### **Repository and source reconciliation**

I reopened your publication-pattern audit, the available local final research dossier, and the current master synthesis dossier on GitHub. The latest verified main commit remains [`1ace52e`](https://github.com/Research-TRR-HI/Breast-Cancer/commit/1ace52ef79dc6090a1ca5eaaa5a0ce9875208c59?utm_source=chatgpt.com).

There are several bibliographic corrections we need to make before assembling the references:

- The actual pretrained model families include GLAM and the Shen End2End classifier, in addition to the six primary configurations.
- The MIAS dataset release has a dataset DOI, which is different from its original 1994 conference description.
- The RSNA competition dataset has a dedicated publication identified in your dossier; we should verify that publication rather than assume the author attribution is Carr et al.
- TRUST must be cited as its actual published version or preprint, not presented as a peer-reviewed journal article unless that status can be verified.
- Statistical methods that have only been proposed, such as multiplicity correction, must not be described as completed analyses.

## **Part 1 — Section-by-section citation blueprint**

The key to staying within 35 references is **reusing references across sections**, not treating every citation occurrence as a new bibliography entry.

| Manuscript section     | Narrative role                                                                     | Citation allocation                                          |
| ---------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Abstract               | Clinical question, study design, quantitative findings, restrained conclusion      | 0                                                            |
| Introduction           | Screening burden, AI workflow, external testing, threshold-transfer gap            | 8–10 unique references initially                             |
| Materials and Methods  | Reporting standards, dataset provenance, exact architectures, statistics           | Approximately 18–20 additional references                    |
| Results                | Your own experimental findings                                                     | 0 by default                                                 |
| Discussion             | Direct comparisons, acquisition shift, clinical evidence standards and limitations | Reuse Introduction citations; introduce remaining references |
| Supplementary material | Model provenance and secondary experimental details                                | Use the same bibliography where possible                     |

I am assigning more space to Methods than the approximate 13–15 citations in your instructions because the study has six dataset families and ten model configurations. Omitting their foundational references merely to preserve an arbitrary section allocation would weaken reproducibility.

The 35-reference ceiling still governs the final submission.

## **Part 2 — Completed master reference pool**

Total reference pool

# **45**

Primary candidates

# **35**

Reserve references

# **10**

**Paper1_Master_Reference_Architecture.md**

Approximately 90 KB · Complete annotated bibliography and manuscript citation blueprint

Download the complete master reference document (.md)⁠

The document contains all 45 formatted references, verified bibliographic metadata, DOI links, available public full-text links, section assignments, scientific justifications, reserve substitution rules, and the complete BibTeX code block.

### **Final citation allocation**

| Slot | Subject                                       | Primary references                          |
| ---- | --------------------------------------------- | ------------------------------------------- |
| A    | Clinical screening burden                     | MAIN-01–02                                  |
| B    | Mammography AI and screening triage           | MAIN-03–08                                  |
| C    | Domain shift and threshold transportability   | MAIN-09–10, 30                              |
| D    | Reporting standards                           | MAIN-11–12                                  |
| E    | Dataset provenance                            | MAIN-13–18                                  |
| F    | Model architectures and pretraining           | MAIN-19–24                                  |
| G    | Statistical methodology                       | MAIN-25–26                                  |
| H    | Direct clinical comparisons                   | MAIN-27–29, 31, 34; reuse earlier citations |
| I    | Editorial perspective                         | MAIN-35                                     |
| J    | Generalization and methodological limitations | MAIN-30, 32–33; reuse earlier citations     |

The Markdown contains a much more detailed subsection-by-subsection mapping, including precisely what each reference supports and what it cannot be used to claim.

### **The most important papers for our thesis**

These deserve particular attention before manuscript writing.

| Reference | Publication                                                                                      | Scientific importance                                                                   |
| --------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| MAIN-08   | [Tourasse et al., 2026](https://doi.org/10.1148/ryai.250989?utm_source=chatgpt.com)              | Closest clinical motivation: identifying low-risk examinations for reduced human review |
| MAIN-09   | [Schurz et al., 2025](https://doi.org/10.1038/s41746-025-01623-0?utm_source=chatgpt.com)         | Direct precedent for calibration-population mismatch                                    |
| MAIN-34   | [Rothwell et al., 2026](https://doi.org/10.1007/s00330-026-12997-4?utm_source=chatgpt.com)       | Latest eight-model screening and triage comparison                                      |
| MAIN-07   | [Graham-Knight et al., 2025](https://doi.org/10.1148/ryai.240287?utm_source=chatgpt.com)         | External commercial AI testing in Canadian screening                                    |
| MAIN-31   | [Bernstein et al., 2026](https://doi.org/10.1371/journal.pdig.0001231?utm_source=chatgpt.com)    | Statistical analysis of risks and benefits of screening AI automation                   |
| MAIN-04   | [Dembrower et al., 2020](https://doi.org/10.1016/S2589-7500\(20\)30185-0?utm_source=chatgpt.com) | Landmark retrospective simulation of AI-based dismissal                                 |
| MAIN-30   | [Lotter et al., 2025](https://doi.org/10.1148/ryai.240861?utm_source=chatgpt.com)                | Acquisition-related performance variation                                               |
| MAIN-06   | [Gommers et al., 2026](https://doi.org/10.1016/S0140-6736\(25\)02464-X?utm_source=chatgpt.com)   | Mature randomized screening evidence, including interval cancers                        |
| MAIN-32   | [Chłędowski et al., 2025](https://doi.org/10.3233/SHTI251263?utm_source=chatgpt.com)             | Existing multi-model mammography benchmark                                              |
| MAIN-33   | [Gabbualoy et al., 2026](https://doi.org/10.3390/s26123911?utm_source=chatgpt.com)               | Existing cross-country and cross-sensor benchmark                                       |

### **Two particularly serious novelty challenges**

**Schurz et al. (2025)** already investigated how differences between calibration and target populations affect mammography AI performance, including differences in scanner vendors, age and breast density. Therefore, we cannot claim that discovering threshold calibration mismatch is itself novel.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

nature.com+1



**Rothwell et al. (25 November 2026)** compared eight commercial AI algorithms using 22,778 mammograms from two UK screening sites, including low-suspicion triage and three-year cancer outcome ascertainment. This is an extremely recent and important competitor. Their low-risk triage workflow redirects examinations to single reading; our experiment investigates hypothetical dismissal using source-selected thresholds.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://link.springer.com\&sz=32)

Springer Nature Link



Our defensible scientific angle remains the specific combination of **source-only threshold selection, high cancer sensitivity, correct noncancer dismissal, paired model comparison and external threshold transportability.** Its novelty still needs to be argued against these closely related studies.

## **Part 3 — Production-ready BibTeX**

**paper1_references.bib**

45 active bibliography entries · UTF-8 · LaTeX, Overleaf and reference-manager compatible

Download paper1_references.bib⁠

**Validation results**

35 primary entries and 10 reserve entries

45 unique DOI identifiers

45 unique citation keys

Successfully parsed using Pandoc’s BibTeX reader

Author counts checked against collected records

Clinical and technical acronym capitalization protected

Missing publication fields not fabricated

The file uses consistent citation keys, for example:

```
\cite{GrahamKnight2025External}
\cite{Tourasse2026SafetyNet}
\cite{Schurz2025Mismatch}
\cite{Lotter2025Acquisition}
\cite{Rothwell2026EightModels}
```

The complete 45-entry BibTeX code block is also included in the Markdown document.

**Do not use&#x20;**`\nocite{*}` in the submitted manuscript, because that would include the entire reserve pool and exceed the journal's reference limit.

## **Important verification exceptions**

I encountered three sources that are indispensable to your actual experiments but whose version-specific DOI registrations I could not independently confirm to your requested standard.

| Source                                                                                                                                                                                                          | Verified publication status | Issue                                        |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | -------------------------------------------- |
| [TRUST — Hajishafiezahramini et al., 2026](https://arxiv.org/abs/2609.00300?utm_source=chatgpt.com)                                                                                                             | arXiv preprint              | DOI registration not independently confirmed |
| [LUMINA — Pan et al., 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Pan_LUMINA_A_Multi-Vendor_Mammography_Benchmark_with_Energy_Harmonization_Protocol_CVPR_2026_paper.html?utm_source=chatgpt.com) | CVPR conference paper       | Proceedings DOI not verified                 |
| [GLAM — Liu et al., 2021](https://proceedings.mlr.press/v143/liu21b.html?utm_source=chatgpt.com)                                                                                                                | Published MIDL proceedings  | Proceedings DOI not verified                 |

The actual papers exist and their identities have been checked. I have not fabricated their DOIs or attached preprint identifiers to different published versions.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+2



They are documented separately in the Markdown, with full author lists and exact publication links.

### **Recommended final submission swaps**

If we retain all ten model configurations and six datasets in the manuscript, I recommend the following substitutions within the 35-reference limit:

| Remove from DOI-only candidate set | Insert exact provenance source |
| ---------------------------------- | ------------------------------ |
| MAIN-03 — McKinney 2020            | TRUST 2026                     |
| MAIN-05 — Early MASAI 2023         | LUMINA 2026                    |
| MAIN-35 — Yao and Chae commentary  | GLAM 2021                      |

We would retain the mature 2026 MASAI results and the strongest primary clinical studies.

This is why I distinguish the **35 DOI-bearing submission candidates** from a completely finalized submission bibliography. Exact attribution to evaluated models and datasets is more important than unnecessarily enforcing a DOI-only preference when legitimate publications have no verified DOI.

The pool also includes two registered dataset records and the DOI-bearing DINOv2 preprint, explicitly identified as such. I verified bibliographic metadata through live sources, but could not independently test every DOI resolver and full-text download.

## **Final deliverables**

**Master Reference Architecture (.md)⁠**

Complete citation blueprint, annotated references, novelty comparison and submission checklist.

**Master BibTeX Library (.bib)⁠**

35 primary candidates, 10 reserves, syntax checked.

I recommend keeping both files alongside `Paper1_Complete_Manuscript_Dossier.md` and `Radiology_AI_2025_2026_Publication_Pattern_Audit_Paper1.md`.

Together, these four documents provide the research evidence, journal requirements, citation architecture and bibliography needed to begin manuscript writing without repeatedly researching the same foundational material. No repository files were modified, and no new model experiments were conducted.