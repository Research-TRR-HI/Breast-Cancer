# Paper 1 — Evidence and Claim Audit (`v2.2.2`)

**Baseline:** `manuscript/paper1/v2.2.1/`  
**Verification Sources:** `reports/paper1/six_model_final/six_model_summary.json`, `reports/paper1/statistical_audit_v2_2_1/stat_audit_v2_2_1.json`, `reports/paper1/expanded/exp1/`, `reports/paper1/expanded/exp2/exp2_summary.json`, `reports/paper1/expanded/exp3/eval/exp3_summary.json`, `reports/paper1/expanded/exp3/imdb_mias/imdb_results.json`, `reports/paper1/expanded/exp3/imdb_mias/mias_results_metrics.csv`, `datasets/nlbs/manifest.csv`, `src/training/calibration.py`.

---

## 1. Numeric Consistency Verification (100% Locked-Report Grounded)

| Claim Area | Audited Values in `v2.2.2` | Locked Ground-Truth Check | Status |
|---|---|---|---|
| **Primary NLBS 4-View (`N = 6,184`, `151` pos, `5,868` clusters)** | `ce_b5`: AUROC `0.7089`, `136/15/1,870/4,163`, Sens `90.07%`, Spec `31.00%`, Dis `30.48%`<br>`trust_b5`: AUROC `0.7040`, `128/23/2,424/3,609`, Sens `84.77%`, Spec `40.18%`, Dis `39.57%`<br>`dinov2_rsna`: AUROC `0.6299`, `148/3/595/5,438`, Sens `98.01%`, Spec `9.86%`, Dis `9.67%`<br>`resnet50_rsna`: AUROC `0.6452`, `147/4/327/5,706`, Sens `97.35%`, Spec `5.42%`, Dis `5.35%`<br>`gmic_pretrained`: AUROC `0.8541`, `147/4/1,497/4,536`, Sens `97.35%`, Spec `24.81%`, Dis `24.27%`<br>`nyu_fourview_pretrained`: AUROC `0.7925`, `151/0/120/5,913`, Sens `100.00%`, Spec `1.99%`, Dis `1.94%` | Verified against `six_model_summary.json` & `stat_audit_v2_2_1.json` | VERIFIED |
| **Positive-Cluster Sensitivity (`N = 149` clusters)** | `134/149`, `126/149`, `146/149`, `145/149`, `145/149`, `149/149` (cluster-miss 99% UB: `17.24%`..`3.04%`) | Verified against `stat_audit_v2_2_1.json` | VERIFIED |
| **Paired Cluster Contrasts (15 pairs, Holm)** | `ce_b5 - trust_b5` Sens sign-flip P = `0.0078` (Holm `0.074`), Dis Z = `-23.42` (log-Holm `2.02e-120`); DEFF `1.016–1.124`; 3 pairs `<1e-300`; unadj perm `<=0.00002` | Verified against `stat_audit_v2_2_1.json` (`tests/test_statistical_audit_v2_2_1.py` 6/6) | VERIFIED |
| **Exp 1 Fine-Tuning (`gmic` / `nyu`)** | `gmic_rsna_finetuned`: AUROC `0.8624`, Sens `96.03%` (`145/151`, `6` miss), Dis `33.15%`<br>`nyu_fourview_rsna_finetuned`: AUROC `0.7846`, Sens `96.69%` (`146/151`, `5` miss), Dis `14.68%` | Verified against Exp 1 JSON & `Table 4 Panel A` | VERIFIED |
| **Exp 2 Category C Pretrained** | `gmic - glam`: `+0.0535` (`+0.0257..+0.0801`); `gmic - end2end`: `+0.3249` (`+0.2653..+0.3823`); `glam - end2end`: `+0.2714`; `nyu - end2end`: `+0.2633` | Verified against `exp2_summary.json` | VERIFIED |
| **Exp 3 CMMD Full (`N = 1,775`, `1,310` pos)** | `ce_b5` `0.6631`/`44.58%`; `trust_b5` `0.6654`/`41.53%`; `dinov2_rsna` `0.6794`/`64.66%`; `resnet50_rsna` `0.5776`/`98.93%`; `gmic_rsna_finetuned` `0.7671`/`94.81%` | Added back to `Table S5` directly from `exp3_summary.json` | VERIFIED |
| **Exp 3 IMDB A (`r1=61`, `r2=223`, `r1+r2=284`) & MIAS (`161`)** | `IMDB A (r1+r2=284)` AUROC `0.5035–0.5515`; `IMDB A r1 (61)` and `IMDB B` (`304/1,359/1,663`) + `MIAS (52 pos)` | Verified against `imdb_results.json` & `mias_results_metrics.csv`; missing rows restored to `Table S6` | VERIFIED |
| **NLBS Vendor Mix (`datasets/nlbs/manifest.csv`)** | `6,181/6,184` (`99.95%`) `GE MEDICAL SYSTEMS`; `3/6,184` `SIEMENS` | Direct Python count from `datasets/nlbs/manifest.csv` | VERIFIED |

---

## 2. Claim Boundary Verification

- **No invented causal ablations, readers, or patient counts:** Explicitly restricts NLBS `5,868` units to patient-like Union-Find clusters, distinguishes image-input pipelines (`26,157` vs `24,736`), and marks pending local IRB determination and human-operator details as `[AUTHOR CONFIRMATION REQUIRED]`.
- **No fabricated significance thresholds:** Sensitivity vs overall dismissal trade-offs are framed continuously without any arbitrary 10% clinical pass/fail boundary.
- **No pooled external screening claims:** NLBS remains the sole external population-screening benchmark; CMMD, LUMINA, IMDB, and MIAS remain unpooled non-screening stress tests.
