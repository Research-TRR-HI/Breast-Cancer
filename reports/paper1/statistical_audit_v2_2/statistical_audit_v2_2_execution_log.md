# Statistical Audit v2.2 Execution Log (Cluster-Aware Inference)

- **Generated (UTC):** `2026-12-10T20:06:26.941816+00:00`
- **Command:** `python scripts/run_statistical_audit_v2_2.py`
- **Software:** Python `3.12.10`, SciPy `1.17.1`, NumPy `2.5.3`, pandas `2.3.3`, scikit-learn `1.9.0`
- **Seed / Bootstrap / Dismissal Permutations:** `seed = 42`, `B = 2000`, `R_perm = 50000`
- **Outputs:** `reports/paper1/statistical_audit_v2_2/stat_audit_v2_2.json` (`sha256: bfdb85078b5338f4ddf248c515fb9657d818099a7b1987edb60820a8773e58e9`)

## Model & Cluster-Level Retention Summary
| Model | TP/FN/TN/FP | Exam CP95 Sens (%) | Cluster All-Ret (149) | Cluster CP95 Sens (%) | Nested Sens 95% CI (%) |
|---|---|---:|---:|---:|---:|
| `ce_b5` | 136/15/1870/4163 | (84.15, 94.33) | 134/149 (89.93%) | (83.94, 94.26) | (73.51, 98.73) |
| `trust_b5` | 128/23/2424/3609 | (78.03, 90.09) | 126/149 (84.56%) | (77.74, 89.96) | (64.73, 98.73) |
| `dinov2_rsna` | 148/3/595/5438 | (94.30, 99.59) | 146/149 (97.99%) | (94.23, 99.58) | (90.19, 100.00) |
| `resnet50_rsna` | 147/4/327/5706 | (93.36, 99.27) | 145/149 (97.32%) | (93.27, 99.26) | (82.16, 99.35) |
| `gmic_pretrained` | 147/4/1497/4536 | (93.36, 99.27) | 145/149 (97.32%) | (93.27, 99.26) | (89.37, 99.37) |
| `nyu_fourview_pretrained` | 151/0/120/5913 | (97.59, 100.00) | 149/149 (100.00%) | (97.55, 100.00) | (96.18, 100.00) |
