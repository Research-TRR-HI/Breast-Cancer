# Statistical Audit v2.2.1 Execution Log (Log-Domain & Cluster-Unit Upgrades)

- **Generated (UTC):** `2026-12-11T07:02:53.038863+00:00`
- **Command:** `python scripts/run_statistical_audit_v2_2_1.py`
- **Software:** Python `3.12.10`, SciPy `1.17.1`, NumPy `2.5.3`, pandas `2.3.3`, scikit-learn `1.9.0`
- **Seed / Bootstrap / MC Perm Floor:** `seed = 42`, `B = 2000`, `R_perm = 50000` (`floor = 0.00002`)
- **Outputs:** `reports/paper1/statistical_audit_v2_2_1/stat_audit_v2_2_1.json` (`sha256: fbb07c2b6a20e3b4ff806e63b187ce051625ff5d53f1c50e77dd8ecbe4de3725`)

## Model FOR, Exam CP99 UB, & Cluster-Level 149-Cluster Miss Upper Bounds
| Model | FOR (FN/Dis) | FOR Cond Cluster 95% CI | Exam CP99 UB* | Cluster Miss (149) | Cluster Miss CP99 UB |
|---|---|---|---:|---|---:|
| `ce_b5` | 0.80% (15/1885) | (0.43%, 1.21%) | 1.41% | 15/149 (10.07%) | 17.24% |
| `trust_b5` | 0.94% (23/2447) | (0.58%, 1.34%) | 1.50% | 23/149 (15.44%) | 23.57% |
| `dinov2_rsna` | 0.50% (3/598) | (0.00%, 1.16%) | 1.67% | 3/149 (2.01%) | 6.58% |
| `resnet50_rsna` | 1.21% (4/331) | (0.29%, 2.54%) | 3.47% | 4/149 (2.68%) | 7.59% |
| `gmic_pretrained` | 0.27% (4/1501) | (0.06%, 0.57%) | 0.77% | 4/149 (2.68%) | 7.59% |
| `nyu_fourview_pretrained` | 0.00% (0/120) | Degenerate (FN=0) | 3.76% | 0/149 (0.00%) | 3.04% |

*Note: Exam CP99 UB assumes independent dismissed examinations; Cluster Miss CP99 UB bounds positive clusters with >=1 missed cancer among N=149 positive clusters.
