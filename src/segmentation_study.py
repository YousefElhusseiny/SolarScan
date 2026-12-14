"""Segmentation studies on the development split (Member 5, Phase 4).

Two one-factor studies from the Pipeline A reference configuration
(contrast stretch, 5x5 Gaussian, 3x3 square opening, min_area 20, scaled to the
image width). Only the ``segmentation`` section changes between runs:

* ``threshold`` study: global (T = 127), Otsu, adaptive mean (block 51, C = 5),
  and Otsu with the Hough busbar mask removed.
* ``detector`` study: Sobel, Prewitt, Roberts, the 4-direction line detector and
  LoG (sigma = 2). Edge strength is binarised with Otsu on the rescaled response.

Run from the repository root:

    python -m src.segmentation_study --study all --image-dir <trainval JPEGImages> \\
        --annotation-dir <trainval Annotations> --author <github-username> --workers 2

Every run appends one row per metric to ``experiments/experiment_log.csv`` and the
per-image results go to ``experiments/runs/<run_id>/``. Only ``dev.txt`` is accepted.
"""

import argparse
import copy
import datetime as dt
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.config import load_pipeline_config
from src.evaluate import evaluate_dataset, read_ids_file, write_evaluation
from src.run_baselines import append_log, summary_rows

REFERENCE_CONFIG = Path("configs/pipeline_a.yaml")
DEV_IDS_NAME = "dev.txt"

STUDIES = {
    "threshold": {
        "global": {"method": "global", "threshold": 127, "dark_objects": True},
        "otsu": {"method": "otsu", "dark_objects": True},
        "adaptive": {"method": "adaptive", "block_size": 51, "c": 5, "dark_objects": True},
        "otsu_no_busbars": {"method": "otsu", "dark_objects": True, "exclude_busbars": True},
    },
    "detector": {
        "sobel": {"method": "sobel"},
        "prewitt": {"method": "prewitt"},
        "roberts": {"method": "roberts"},
        "lines": {"method": "lines"},
        "log": {"method": "log", "sigma": 2.0},
    },
}


def study_configs(study: str, reference: dict) -> list[tuple[str, dict]]:
    """Return ``(variant, config)`` pairs for one study, or for both with ``"all"``.

    Each config is a deep copy of ``reference`` with only ``segmentation`` replaced,
    and a name ``<reference name>-<study>-<variant>`` so log rows stay distinct.
    """
    names = list(STUDIES) if study == "all" else [study]
    if any(name not in STUDIES for name in names):
        raise ValueError(f"unknown study {study!r}; use one of {sorted(STUDIES)} or 'all'")
    pairs = []
    for name in names:
        for variant, segmentation in STUDIES[name].items():
            config = copy.deepcopy(reference)
            config["segmentation"] = copy.deepcopy(segmentation)
            config["name"] = f"{reference.get('name', 'reference')}-{name}-{variant}"
            pairs.append((f"{name}/{variant}", config))
    return pairs


def _evaluate(job: tuple) -> tuple:
    """Worker: evaluate one config on the given IDs and time it."""
    image_dir, annotation_dir, config, ids = job
    start = time.perf_counter()
    summary = evaluate_dataset(image_dir, annotation_dir, config, ids=ids)
    return summary, time.perf_counter() - start


def run_studies(
    image_dir: str | Path,
    annotation_dir: str | Path,
    ids: Sequence[str],
    *,
    study: str,
    author: str,
    log_path: str | Path,
    runs_dir: str | Path = "experiments/runs",
    reference_path: str | Path = REFERENCE_CONFIG,
    workers: int = 1,
) -> list[dict[str, str]]:
    """Evaluate every variant of the chosen study and append the results to the log.

    Returns the log rows written, in the order of ``study_configs``.
    """
    if not isinstance(author, str) or not author.strip():
        raise ValueError("author must be a nonempty GitHub username")
    if not ids:
        raise ValueError("no image IDs to evaluate")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    pairs = study_configs(study, load_pipeline_config(reference_path))
    jobs = [(str(image_dir), str(annotation_dir), config, list(ids)) for _, config in pairs]
    if workers == 1:
        results = [_evaluate(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate, jobs))

    date = dt.date.today().isoformat()
    rows = []
    for (variant, config), (summary, elapsed) in zip(pairs, results):
        run_id = f"{date}-{config['name']}"
        write_evaluation(Path(runs_dir) / run_id, summary)
        variant_rows = summary_rows(
            summary, config, run_id=run_id, author=author, date=date, time_s=elapsed
        )
        for row in variant_rows:
            row["stage"] = "segmentation"
            row["notes"] = (
                f"{variant} study; dev split, {summary.image_count} images; "
                f"reference {Path(reference_path).name}; worst {summary.worst_image_id}"
            )
        append_log(log_path, variant_rows)
        rows.extend(variant_rows)
        print(
            f"{variant:<28} IoU {summary.mean_iou:.4f}  "
            f"F1@0.3 {summary.detection_at_0_3['f1']:.4f}  "
            f"count error {summary.mean_count_error:.1f}  ({elapsed:.0f} s)"
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--study", default="all", help="threshold, detector or all")
    parser.add_argument("--image-dir", required=True, help="trainval image folder")
    parser.add_argument("--annotation-dir", required=True, help="trainval XML folder")
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument("--limit", type=int, help="first N dev IDs only (smoke test)")
    parser.add_argument("--author", required=True, help="your GitHub username")
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    if Path(args.ids_file).name != DEV_IDS_NAME:
        parser.error("segmentation studies use the dev split only (data/splits/dev.txt)")
    ids = read_ids_file(args.ids_file)
    if args.limit is not None:
        ids = ids[: args.limit]
    run_studies(
        args.image_dir,
        args.annotation_dir,
        ids,
        study=args.study,
        author=args.author,
        log_path=args.log,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
