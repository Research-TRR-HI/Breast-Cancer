# Statistical Audit v2.1 Execution Log

- **Generated (UTC):** `2026-12-10T19:17:05.163785+00:00`
- **Command:** `python scripts/run_statistical_audit_v2_1.py`
- **Software:** Python `3.12.10`, SciPy `1.17.1`, NumPy `2.5.3`, pandas `2.3.3`, scikit-learn `1.9.0`
- **Seed / Bootstrap Replicates:** `seed = 42`, `B = 2000`
- **Outputs:** `reports/paper1/statistical_audit_v2_1/stat_audit_v2_1.json` (`sha256: ecad0b4470d6d190901dc136d622f52fd0aea5432357ee7478da5e20a347e398`)

## Model Verification Summary
| Model | TP/FN/TN/FP | Exact CP95 Sens (%) | Cond Spec 95% CI (%) | Nested Sens 95% CI (%) | Nested Dis 95% CI (%) |
|---|---|---:|---:|---:|---:|
| `ce_b5` | 136/15/1870/4163 | (84.15, 94.33) | (29.75, 32.17) | (73.51, 98.73) | (15.08, 56.42) |
| `trust_b5` | 128/23/2424/3609 | (78.03, 90.09) | (38.91, 41.48) | (64.73, 98.73) | (14.09, 65.58) |
| `dinov2_rsna` | 148/3/595/5438 | (94.30, 99.59) | (9.09, 10.61) | (90.19, 100.00) | (6.72, 24.05) |
| `resnet50_rsna` | 147/4/327/5706 | (93.36, 99.27) | (4.83, 6.01) | (82.16, 99.35) | (4.60, 20.81) |
| `gmic_pretrained` | 147/4/1497/4536 | (93.36, 99.27) | (23.65, 25.93) | (89.37, 99.37) | (12.28, 52.68) |
| `nyu_fourview_pretrained` | 151/0/120/5913 | (97.59, 100.00) | (1.64, 2.37) | (96.18, 100.00) | (1.59, 21.94) |
