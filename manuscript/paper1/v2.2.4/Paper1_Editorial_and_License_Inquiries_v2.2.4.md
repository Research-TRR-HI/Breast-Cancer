# Paper 1 — Draft Editorial & Rights-Holder Inquiries (`v2.2.4`)

> **IMPORTANT:** These are **ready-to-send draft emails ONLY**. No automated email has been sent. Corresponding author review and manual dispatch are required where unresolved external confirmations apply.

---

## 1. Draft Inquiry to *Radiology: Artificial Intelligence* Editorial Office

**To:** `rad-ai@rsna.org`  
**Subject:** Pre-Submission Administrative Clarification — Secondary Evaluation of Public Datasets by Independent Researchers (*Beyond Cancer Detection* / Screening Mammography AI)

Dear *Radiology: Artificial Intelligence* Editorial Office,

We are preparing an Original Research submission titled *"External Evaluation of Source-Calibrated Mammography AI for High-Sensitivity Triage in a Canadian Screening Cohort"* (authored by Tahsin Raihan Robbani, BSc, and Hasin Ishrak, BSc; corresponding author: Tahsin Raihan Robbani). Prior to final Editorial Manager upload, we respectfully request brief editorial guidance on three administrative points to ensure full policy compliance:

1. **Retrospective Secondary Analysis of Public De-Identified Archives (Ethics Documentation):** Both authors are independent researchers who accessed six publicly available, fully de-identified imaging archives from their official repositories (RSNA-SMBC, NL-Breast-Screening [`HREB #2025.020`], CMMD, LUMINA, IMDB [`AIIMS IEC AIIMSA1985/06.08.2024`], and MIAS v1.21). We did not collect original patient data, contact participants, perform clinical interventions, or apply for a separate local institutional ethics approval, exemption, or waiver. Could you confirm whether citing the documented original dataset ethical approvals and stating transparently that no separate secondary-analysis approval, exemption, or waiver was obtained satisfies *Radiology: Artificial Intelligence* ethics requirements, or whether a formal external ethics determination letter is required before review?
2. **Independent Researcher Affiliation Representation:** Both authors completed awarded BSc degrees in Computer Science and Engineering prior to conducting this work independently, without university sponsorship, institutional resources, or academic supervision. We currently list *"Independent Researchers, Dhaka, Bangladesh"* on the Full Title Page and omit any former university affiliation. Please confirm this representation is acceptable within Editorial Manager metadata.
3. **Code Repository Link Under Double-Anonymized Review:** In *Materials and Methods*, we include our public source-code repository URL (`https://github.com/Research-TRR-HI/Breast-Cancer`, code revision `f85284802d82e756c10f8516c9a00c664d211e81`) as recommended for code transparency. Because the GitHub organization string (`TRR-HI`) embeds author initials, would you prefer that we keep this repository URL inside the blinded Methods text or isolate it to the Full Title Page / anonymized mirror for double-blind peer review?

Thank you for your guidance and time.

Sincerely,  
Tahsin Raihan Robbani, BSc (Corresponding Author, on behalf of Tahsin Raihan Robbani and Hasin Ishrak)  
Independent Researchers, Dhaka, Bangladesh  
52 East Hazipara, Rampura, Dhaka-1219, Bangladesh  
Email: `tahsinraihanrobbani@gmail.com` | Tel: `+8801558216010`  
ORCID: `https://orcid.org/0009-0001-8263-217X`

---

## 2. Draft Clarification Inquiry to New York University Office of Industrial Liaison (`nyukat/GLAM`)

**To:** New York University Office of Industrial Liaison (`Tel: +1-212-263-8178`, per `nyukat/GLAM/LICENSE`)  
**Subject:** Runtime PyTorch 2.x Compatibility Clarification for Internal Non-Commercial Evaluation of `nyukat/GLAM`

Dear NYU Office of Industrial Liaison,

We are writing as independent academic researchers conducting an unpublished, non-commercial comparative evaluation of publicly released breast-cancer screening models (evaluating `nyukat/GLAM`, checkpoint `model_joint.ckpt`, strictly internally without commercial use, fine-tuning, weight alteration, or redistribution).

When executing the published `nyukat/GLAM` PyTorch model under PyTorch 2.5.1, the upstream helper `common_functions.get_max_window` raises an environment error due to deprecated PyTorch 1.x implicit tensor floor division (`max_linear_idx // W_map`). For internal runtime execution only, our wrapper applied a non-persistent in-memory compatibility replacement (`torch.div(max_linear_idx, W_map, rounding_mode="floor")`) that preserves identical mathematical floor-division semantics without modifying `model_joint.ckpt`, upstream repository source files, or model architecture, and without any redistribution or sublicensing.

Because clause (3) of the `nyukat/GLAM` `LICENSE` states *"no rights to modify this model are granted"*, could you please confirm whether this internal PyTorch 2.x runtime compatibility adjustment is acceptable under your non-commercial academic evaluation license, or grant written permission for reporting this evaluation in a peer-reviewed journal manuscript? If permission is not granted, we will be glad to follow your guidance accordingly.

Thank you very much for your consideration.

Sincerely,  
Tahsin Raihan Robbani, BSc & Hasin Ishrak, BSc  
Independent Researchers, Dhaka, Bangladesh  
Email: `tahsinraihanrobbani@gmail.com`
