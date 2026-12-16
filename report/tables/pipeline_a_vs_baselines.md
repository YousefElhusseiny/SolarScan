| Pipeline | Box-union IoU (mean ± std) | F1 @ 0.3 | Precision @ 0.3 | Recall @ 0.3 | F1 @ 0.5 | Count error | Time / image (s) | Images | run_id |
|---|---|---|---|---|---|---|---|---|---|
| Baseline 1 — threshold 127 | 0.273 ± 0.371 | 0.001 | 0.000 | 0.314 | 0.001 | 1,789.6 | 0.06 | 3,150 | `2026-11-26-baseline_trivial` |
| Baseline 2 — Otsu + 3×3 opening | 0.273 ± 0.370 | 0.008 | 0.004 | 0.215 | 0.007 | 93.0 | 0.03 | 3,150 | `2026-11-26-baseline_simple` |
| Pipeline A | 0.273 ± 0.370 | 0.013 | 0.007 | 0.214 | 0.012 | 51.7 | 0.10 | 3,150 | `2026-12-14-pipeline_a-threshold-otsu` |
