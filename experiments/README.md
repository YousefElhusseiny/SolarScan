# Experiments

- `experiment_log.csv` — one row per run. Columns: run_id, date (YYYY-MM-DD), author
  (GitHub username), pipeline, stage, method, params (JSON), seed, time_s, metric_name,
  metric_value_dev, notes.
- `runs/` — ignored per-image evaluator output and failure summaries; do not commit raw data.
- `figures/` — figures used in the report (stage-by-stage images, spectra, plots).
- Tuning is one factor at a time from a fixed reference configuration, on the dev set only.
- Evaluate the held-out test manifest once, after the final configuration has been selected.

## Baselines (Phase 2)

Run both baselines on the dev split and append their rows to `experiment_log.csv`:

```
python -m src.run_baselines --image-dir <trainval JPEGImages> \
    --annotation-dir <trainval Annotations> --author <github-username>
```

Per-image CSVs and summaries go to `experiments/runs/<date>-<baseline>/` (git-ignored);
commit only the log rows.

## Studies

- Segmentation threshold and detector studies (full dev, about 40 min on 2 cores):
  `python -m src.segmentation_study --study all --image-dir <trainval JPEGImages>
  --annotation-dir <trainval Annotations> --author <github-username> --workers 2`.
- Block diagrams of Pipelines A–C (from the configs): `python -m src.block_diagrams`.
- Restoration PSNR per noise type: `python -m src.psnr_study --out experiments/psnr_<name>.csv`.
  Synthetic runs are dry runs only; log real dev-set runs in `experiment_log.csv`.
- Morphology studies, full dev set (role 6):

  ```
  python -m src.morphology_study --study all --image-dir <trainval JPEGImages> \
      --annotation-dir <trainval Annotations> --author <github-username> --workers 2
  ```

  `--study element` evaluates `baseline_simple` with square/disk openings at sizes 3, 5
  and 7 (6 runs). `--study order` is **Ablation 4**: the Pipeline A reference with a 3 px
  disk opening and a 5 px disk closing, opening-then-closing vs closing-then-opening
  (2 runs). `all` runs both. The default is every ID in `dev.txt`; `--sample-size N`
  evaluates a seeded N-image sample instead, which is a smoke test, not a result.
- Resolution and gray-level study, full dev set (role 2):

  ```
  python -m src.resolution_study --image-dir <trainval JPEGImages> \
      --annotation-dir <trainval Annotations> --author <github-username> --workers 2
  ```

  Runs both baselines at full vs half resolution (`src.data.downsample`, factor 2) and
  256 vs 64 gray levels (`src.data.quantize_gray_levels`): 2 × 4 runs. Masks and boxes
  are mapped back to the original size, so every variant is scored against the same
  full-resolution annotations. Rows have stage `data` and method `full-256`, `half-64`, …
- Report tables from logged runs (nothing is re-run): `python -m src.results_table
  --row "LABEL=<run_id or pipeline>" … --out report/tables/<name>.md`.
- Each study writes per-image results to `experiments/runs/<run_id>/` (git-ignored) and
  appends one row per metric to `experiment_log.csv`. `src.evaluate` also accepts
  `--limit N` for quick deterministic checks.

## Dev baseline results (26 Nov 2026)

`python -m src.run_baselines` on all 3,150 dev images (8 in-scope classes). Full rows in
`experiment_log.csv`; per-image CSVs were written to `experiments/runs/` (git-ignored).

| Baseline | Box-union IoU (mean ± std) | F1 @ IoU 0.3 | Count error | Boxes per image (median) | Time / image |
|---|---|---|---|---|---|
| 1 — threshold 127 | 0.273 ± 0.371 | 0.001 | 1,789.6 | 1,544 | 0.05 s |
| 2 — Otsu + 3×3 opening | 0.273 ± 0.370 | 0.008 | 93.0 | 106 | 0.03 s |

Reading: only 4 dev images are defect-free, and both baselines mark most of the cell dark,
so the union box covers the defect (IoU ≈ 0.27) while almost every individual box is a false
positive (F1 ≈ 0). Opening cuts the box count 17×, but doesn't fix localisation. These are
the numbers Pipelines A–C must beat: fewer, tighter boxes.

## Segmentation studies (14 Dec 2026, Phase 4)

`python -m src.segmentation_study --study all --workers 2` on all 3,150 dev images. Reference:
Pipeline A (contrast stretch 1–99 %, 5×5 Gaussian σ = 1, 3×3 square opening, min_area 20,
scaled to the image width); only the segmentation method changes. Edge methods binarise the
rescaled strength with Otsu. Rows in `experiment_log.csv` (stage `segmentation`).

| Study | Method | Box-union IoU (mean ± std) | F1 @ 0.3 | Precision | Recall | Count error | Time / image |
|---|---|---|---|---|---|---|---|
| Threshold | Global, T = 127 | 0.273 ± 0.371 | 0.013 | 0.006 | 0.250 | 64.7 | 0.10 s |
| Threshold | **Otsu** | 0.273 ± 0.370 | **0.013** | 0.007 | 0.215 | **51.7** | 0.10 s |
| Threshold | Adaptive mean (51, C = 5) | 0.188 ± 0.313 | 0.006 | 0.003 | 0.607 | 322.2 | 0.12 s |
| Threshold | Otsu, busbars removed (Hough) | **0.301** ± 0.409 | 0.010 | 0.005 | 0.235 | 79.3 | 0.27 s |
| Detector | Sobel | 0.061 ± 0.110 | 0.002 | 0.001 | 0.090 | 180.5 | 0.13 s |
| Detector | Prewitt | 0.061 ± 0.112 | 0.002 | 0.001 | 0.090 | 179.3 | 0.14 s |
| Detector | Roberts | 0.057 ± 0.118 | 0.001 | 0.001 | 0.080 | 195.5 | 0.12 s |
| Detector | Line detector (4 directions) | 0.029 ± 0.063 | 0.000 | 0.000 | 0.010 | 233.6 | 0.19 s |
| Detector | LoG, σ = 2 | 0.062 ± 0.150 | 0.001 | 0.001 | 0.125 | 392.7 | 0.17 s |

Reading:

- **Otsu is the threshold to keep.** It matches global thresholding on IoU, has the best F1 and
  the lowest count error (51.7, vs 93.0 for Baseline 2): Pipeline A's preprocessing plus Otsu
  removes 44 % of the false regions of the baseline. Adaptive thresholding finds the most
  defects (recall 0.61) but marks so much texture that precision and count error collapse.
- **Removing busbars helps localisation, not counting.** IoU rises from 0.273 to 0.301 because
  the union box stops covering the grid lines, but some defects that touch a busbar are cut
  away, so F1 drops. It also costs 2.6× the time (Hough per image).
- **Edge detectors do not suit this task on their own.** Gradient and LoG responses are
  strongest on busbars, fingers and cell borders, so after Otsu the mask is mostly grid
  outlines; boxes no longer cover defect interiors (IoU 0.03–0.06). Sobel and Prewitt are
  equivalent; Roberts (2×2) is slightly worse; the line detector is the worst.
- Decision for tuning: Pipeline A keeps Otsu (threshold factor closed). Pipeline B's adaptive
  threshold needs a larger block or C before it can compete; tune those two next. Busbar
  removal goes into Ablation 2 next to the frequency-domain notch.
- Times are per image with two studies running in parallel on 2 CPU cores.

## Pipeline A vs baselines (full dev, Phase 4)

All three rows are full-dev runs already in `experiment_log.csv`. Pipeline A is the
`pipeline_a-threshold-otsu` run of the segmentation study: its parameters are exactly
`configs/pipeline_a.yaml` (contrast stretch 1–99 %, 5×5 Gaussian σ = 1, Otsu, 3×3 square
opening, min_area 20, scaled to the image width). Regenerate with:

```
python -m src.results_table \
    --row "Baseline 1 — threshold 127=2026-11-26-baseline_trivial" \
    --row "Baseline 2 — Otsu + 3×3 opening=2026-11-26-baseline_simple" \
    --row "Pipeline A=2026-12-14-pipeline_a-threshold-otsu" \
    --out report/tables/pipeline_a_vs_baselines.md
```

| Pipeline | Box-union IoU (mean ± std) | F1 @ 0.3 | Precision @ 0.3 | Recall @ 0.3 | F1 @ 0.5 | Count error | Time / image (s) |
|---|---|---|---|---|---|---|---|
| Baseline 1 — threshold 127 | 0.273 ± 0.371 | 0.001 | 0.000 | 0.314 | 0.001 | 1,789.6 | 0.06 |
| Baseline 2 — Otsu + 3×3 opening | 0.273 ± 0.370 | 0.008 | 0.004 | 0.215 | 0.007 | 93.0 | 0.03 |
| **Pipeline A** | 0.273 ± 0.370 | **0.013** | **0.007** | 0.214 | **0.012** | **51.7** | 0.10 |

Reading:

- Pipeline A beats both baselines on every box-level metric: F1 @ 0.3 rises from 0.008 to
  0.013 (+63 %) and the count error falls from 93.0 to 51.7 (−44 %), at the same recall.
  Contrast stretching and smoothing before Otsu, and the larger scaled `min_area`, remove
  many of the small false regions that Baseline 2 still keeps.
- Box-union IoU does not move (0.273): all three still mark most of the cell dark, so the
  union of predicted boxes covers the whole cell and IoU equals the defect's share of it.
  Pipeline A improves *which* boxes it finds, not the overall dark area; localisation needs
  busbar removal or a local threshold (Pipelines B and C, Ablation 2).
- F1 stays far below 0.1: precision (0.007) is the bottleneck, not recall. This is what the
  morphology study and Ablation 4 target next.
