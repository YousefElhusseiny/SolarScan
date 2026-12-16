"""Resolution and gray-level study on the development split (Member 2, Phase 4).

Runs the baselines on reduced copies of each dev image and scores them against the
original full-resolution annotations. Four variants per baseline:

    full resolution, 256 levels  (reference)    half resolution, 256 levels
    full resolution,  64 levels                 half resolution,  64 levels

Half resolution uses ``src.data.downsample`` (nearest neighbour, factor 2); 64 levels
uses ``src.data.quantize_gray_levels``. The pipeline runs on the reduced image; its
mask is repeated back to the original size and its boxes are mapped to the pixels
they cover, so every variant is scored on the same full-resolution ground truth.

Run from the repository root on the full dev set (3,150 images):

    python -m src.resolution_study --image-dir <trainval JPEGImages> \\
        --annotation-dir <trainval Annotations> --author <github-username> --workers 2

Every run appends one row per metric to ``experiments/experiment_log.csv`` and writes
per-image results to ``experiments/runs/<run_id>/``. Only ``dev.txt`` is accepted.
"""

import argparse
import copy
import datetime as dt
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import load_pipeline_config
from src.data import downsample, quantize_gray_levels
from src.evaluate import evaluate_dataset, read_ids_file, write_evaluation
from src.pipeline import Box, PipelineResult, run
from src.run_baselines import append_log, summary_rows

DEFAULT_CONFIGS = ("configs/baseline_trivial.yaml", "configs/baseline_simple.yaml")
VARIANTS = ((1, 256), (2, 256), (1, 64), (2, 64))  # (downsample factor, gray levels)


def _bin_edges(full: int, reduced: int) -> np.ndarray:
    """Start of each reduced pixel's span in the full axis, plus the end (``full``).

    Matches ``src.data.downsample``: reduced index ``i`` samples full index
    ``i * full // reduced`` and stands for full indices up to the next start.
    """
    return (np.arange(reduced + 1) * full) // reduced


def upsample_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Repeat each pixel of a reduced ``bool`` mask over the full-size pixels it covers.

    Args:
        mask: ``bool`` (h, w) mask computed on a downsampled image.
        shape: Original image shape (H, W), with H >= h and W >= w.

    Returns:
        ``bool`` mask with shape (H, W).
    """
    height, width = shape
    if mask.ndim != 2 or mask.shape[0] > height or mask.shape[1] > width:
        raise ValueError("mask must be 2-D and no larger than the target shape")
    rows = np.diff(_bin_edges(height, mask.shape[0]))
    cols = np.diff(_bin_edges(width, mask.shape[1]))
    return np.repeat(np.repeat(mask, rows, axis=0), cols, axis=1)


def upscale_boxes(
    boxes: Sequence[Box], reduced_shape: tuple[int, int], shape: tuple[int, int]
) -> list[Box]:
    """Map inclusive boxes on a reduced image to the full-size pixels they cover."""
    row_edges = _bin_edges(shape[0], reduced_shape[0])
    col_edges = _bin_edges(shape[1], reduced_shape[1])
    return [
        (
            int(col_edges[x0]),
            int(row_edges[y0]),
            int(col_edges[x1 + 1] - 1),
            int(row_edges[y1 + 1] - 1),
        )
        for x0, y0, x1, y1 in boxes
    ]


@dataclass(frozen=True)
class ReducedRunner:
    """Pipeline runner that reduces resolution and/or gray levels before ``run``.

    A frozen dataclass (not a closure) so it can be sent to worker processes.
    """

    factor: int = 1
    levels: int = 256

    def __call__(self, image: np.ndarray, config: dict) -> PipelineResult:
        reduced = downsample(image, self.factor) if self.factor > 1 else image
        if self.levels < 256:
            reduced = quantize_gray_levels(reduced, self.levels)
        result = run(reduced, config)
        if reduced.shape == image.shape:
            return result
        mask = upsample_mask(result.mask, image.shape)
        return PipelineResult(
            mask=mask,
            boxes=upscale_boxes(result.boxes, reduced.shape, image.shape),
            area_pct=100.0 * float(mask.mean()),
            stages=result.stages,
            timings_s=result.timings_s,
        )


def variant_name(factor: int, levels: int) -> str:
    """Short label such as ``full-256`` or ``half-64``."""
    resolution = "full" if factor == 1 else ("half" if factor == 2 else f"1of{factor}")
    return f"{resolution}-{levels}"


def _evaluate(job: tuple) -> tuple:
    """Worker: evaluate one (config, variant) on the given IDs and time it."""
    image_dir, annotation_dir, config, ids, factor, levels = job
    start = time.perf_counter()
    summary = evaluate_dataset(
        image_dir, annotation_dir, config, ids=ids,
        pipeline_runner=ReducedRunner(factor, levels),
    )
    return summary, time.perf_counter() - start


def run_study(
    image_dir: str | Path,
    annotation_dir: str | Path,
    ids: Sequence[str],
    *,
    author: str,
    log_path: str | Path,
    config_paths: Sequence[str | Path] = DEFAULT_CONFIGS,
    variants: Sequence[tuple[int, int]] = VARIANTS,
    runs_dir: str | Path | None = "experiments/runs",
    workers: int = 1,
) -> list[dict[str, str]]:
    """Evaluate every config at every (factor, levels) variant and log the results."""
    if not isinstance(author, str) or not author.strip():
        raise ValueError("author must be a nonempty GitHub username")
    if not ids:
        raise ValueError("no image IDs to evaluate")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    plan = []
    for config_path in config_paths:
        base = load_pipeline_config(config_path)
        for factor, levels in variants:
            config = copy.deepcopy(base)
            config["name"] = f"{base.get('name', Path(config_path).stem)}-" + variant_name(
                factor, levels
            )
            plan.append((config, factor, levels))
    jobs = [
        (str(image_dir), str(annotation_dir), config, list(ids), factor, levels)
        for config, factor, levels in plan
    ]
    if workers == 1:
        results = [_evaluate(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate, jobs))

    date = dt.date.today().isoformat()
    rows: list[dict[str, str]] = []
    for (config, factor, levels), (summary, elapsed) in zip(plan, results):
        run_id = f"{date}-{config['name']}"
        if runs_dir is not None:
            write_evaluation(Path(runs_dir) / run_id, summary)
        run_rows = summary_rows(
            summary, config, run_id=run_id, author=author, date=date, time_s=elapsed
        )
        for row in run_rows:
            row["stage"] = "data"
            row["method"] = variant_name(factor, levels)
            row["notes"] = (
                f"resolution/gray-level study; downsample factor {factor} "
                f"(nearest), {levels} gray levels; scored at full resolution; "
                f"dev split, {summary.image_count} images; "
                f"worst {summary.worst_image_id}"
            )
        append_log(log_path, run_rows)
        rows.extend(run_rows)
        print(
            f"{config['name']:<28} IoU {summary.mean_iou:.4f}  "
            f"F1@0.3 {summary.detection_at_0_3['f1']:.4f}  "
            f"count error {summary.mean_count_error:.1f}  ({elapsed:.0f} s)"
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image-dir", required=True, help="trainval image folder")
    parser.add_argument("--annotation-dir", required=True, help="trainval XML folder")
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--configs", nargs="+", default=list(DEFAULT_CONFIGS))
    parser.add_argument("--limit", type=int, help="first N dev IDs only (smoke test)")
    parser.add_argument("--author", required=True, help="your GitHub username")
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--runs-dir", default="experiments/runs")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    if Path(args.ids_file).name != "dev.txt":
        parser.error("the resolution study uses the dev split only (data/splits/dev.txt)")
    ids = read_ids_file(args.ids_file)
    if args.limit is not None:
        ids = ids[: args.limit]
    run_study(
        args.image_dir,
        args.annotation_dir,
        ids,
        author=args.author,
        log_path=args.log,
        config_paths=args.configs,
        runs_dir=args.runs_dir,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
