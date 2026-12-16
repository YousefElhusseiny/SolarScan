"""Morphology studies on the development split (Member 6, Phase 4).

Two studies, each appending one row per metric to ``experiments/experiment_log.csv``
and writing per-image results to ``experiments/runs/<run_id>/``:

* ``element``: structuring-element shape x size. ``baseline_simple`` (Otsu + one
  opening) with the opening's element set to square or disk at 3, 5 and 7 px.
* ``order`` (Ablation 4): opening-then-closing vs closing-then-opening. The
  Pipeline A reference with its morphology replaced by a 3 px disk opening and a
  5 px disk closing, in both orders. Nothing else changes between the two runs.

Run from the repository root on the full dev set (3,150 images):

    python -m src.morphology_study --study all --image-dir <trainval JPEGImages> \\
        --annotation-dir <trainval Annotations> --author <github-username> --workers 2

``--sample-size N`` evaluates a seeded N-image dev sample instead (smoke test only;
sample runs are not results). The study only accepts ``dev.txt``; never pass test-set
folders or IDs.
"""

import argparse
import copy
import datetime as dt
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.config import load_pipeline_config
from src.evaluate import evaluate_dataset, read_ids_file, write_evaluation
from src.run_baselines import append_log, summary_rows

OPENING_SHAPES = ("square", "disk")
OPENING_SIZES = (3, 5, 7)
BASE_CONFIG = Path("configs/baseline_simple.yaml")
ORDER_REFERENCE = Path("configs/pipeline_a.yaml")
ORDER_OPENING = {"op": "opening", "shape": "disk", "size": 3}
ORDER_CLOSING = {"op": "closing", "shape": "disk", "size": 5}
STUDIES = ("element", "order")


def select_dev_sample(
    ids: Sequence[str],
    sample_size: int,
    seed: int,
) -> list[str]:
    """Choose a reproducible, sorted sample without replacement from dev IDs."""
    if not ids:
        raise ValueError("dev IDs must not be empty")
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
        or not 1 <= sample_size <= len(ids)
    ):
        raise ValueError("sample_size must be between 1 and the number of dev IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("dev IDs must be unique")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    chosen = np.random.default_rng(seed).choice(ids, size=sample_size, replace=False)
    return sorted(str(image_id) for image_id in chosen)


def element_configs(base_config: dict) -> list[tuple[str, dict]]:
    """Return ``(variant, config)`` for square/disk openings at sizes 3, 5 and 7."""
    if base_config.get("name") != "baseline_simple":
        raise ValueError("morphology study requires the baseline_simple configuration")
    pairs = []
    for shape in OPENING_SHAPES:
        for size in OPENING_SIZES:
            config = copy.deepcopy(base_config)
            config["morphology"] = [{"op": "opening", "shape": shape, "size": size}]
            config["name"] = f"baseline_simple-opening-{shape}-{size}"
            pairs.append((f"opening {shape}/{size}", config))
    return pairs


def order_configs(reference: dict) -> list[tuple[str, dict]]:
    """Return the two Ablation 4 configs: opening-then-closing and closing-then-opening.

    Both use the same 3 px disk opening and 5 px disk closing; only their order differs.
    """
    base_name = reference.get("name", "reference")
    orders = {
        "open_close": [ORDER_OPENING, ORDER_CLOSING],
        "close_open": [ORDER_CLOSING, ORDER_OPENING],
    }
    pairs = []
    for variant, ops in orders.items():
        config = copy.deepcopy(reference)
        config["morphology"] = copy.deepcopy(ops)
        config["name"] = f"{base_name}-order-{variant}"
        pairs.append((f"order {variant}", config))
    return pairs


def _evaluate(job: tuple) -> tuple:
    """Worker: evaluate one config on the given IDs and time it."""
    image_dir, annotation_dir, config, ids = job
    start = time.perf_counter()
    summary = evaluate_dataset(image_dir, annotation_dir, config, ids=ids)
    return summary, time.perf_counter() - start


def _run_configs(
    pairs: list[tuple[str, dict]],
    image_dir: str | Path,
    annotation_dir: str | Path,
    ids: list[str],
    *,
    method: str,
    note: str,
    seed: int,
    author: str,
    log_path: str | Path,
    runs_dir: str | Path | None,
    workers: int,
) -> list[dict[str, str]]:
    jobs = [(str(image_dir), str(annotation_dir), config, ids) for _, config in pairs]
    if workers == 1:
        results = [_evaluate(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate, jobs))

    date = dt.date.today().isoformat()
    all_rows = []
    for (variant, config), (summary, elapsed) in zip(pairs, results):
        run_id = f"{date}-{config['name']}"
        if runs_dir is not None:
            write_evaluation(Path(runs_dir) / run_id, summary)
        rows = summary_rows(
            summary, config, run_id=run_id, author=author, date=date, time_s=elapsed
        )
        for row in rows:
            row["stage"] = "morphology"
            row["method"] = method
            row["seed"] = str(seed)
            row["notes"] = (
                f"{variant}; {note}; {summary.image_count} images; "
                f"worst={summary.worst_image_id}"
            )
        append_log(log_path, rows)
        all_rows.extend(rows)
        print(
            f"{variant:<24} IoU {summary.mean_iou:.4f}  "
            f"F1@0.3 {summary.detection_at_0_3['f1']:.4f}  "
            f"count error {summary.mean_count_error:.1f}  "
            f"({len(ids)} dev images, {elapsed:.0f} s)"
        )
    return all_rows


def run_study(
    image_dir: str | Path,
    annotation_dir: str | Path,
    dev_ids: Sequence[str],
    *,
    sample_size: int | None = None,
    seed: int = 0,
    author: str,
    log_path: str | Path,
    study: str = "element",
    config_path: str | Path = BASE_CONFIG,
    order_reference_path: str | Path = ORDER_REFERENCE,
    runs_dir: str | Path | None = None,
    workers: int = 1,
) -> list[dict[str, str]]:
    """Evaluate the chosen morphology study and append its rows to the log.

    Args:
        dev_ids: IDs from ``data/splits/dev.txt``.
        sample_size: ``None`` (default) evaluates every dev ID; an integer evaluates
            a seeded sample of that size (smoke test).
        study: ``element``, ``order`` (Ablation 4) or ``all``.
        runs_dir: Where to write per-image CSVs and summaries; ``None`` skips them.
        workers: Parallel processes, one config per process.

    Returns:
        The log rows written, one per metric per configuration.
    """
    if not isinstance(author, str) or not author.strip():
        raise ValueError("author must be a nonempty GitHub username")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    studies = list(STUDIES) if study == "all" else [study]
    if any(name not in STUDIES for name in studies):
        raise ValueError(f"unknown study {study!r}; use one of {list(STUDIES)} or 'all'")
    if sample_size is None:
        if not dev_ids:
            raise ValueError("dev IDs must not be empty")
        if len(set(dev_ids)) != len(dev_ids):
            raise ValueError("dev IDs must be unique")
        selected_ids = list(dev_ids)
        scope = "full data/splits/dev.txt"
    else:
        selected_ids = select_dev_sample(dev_ids, sample_size, seed)
        scope = f"{sample_size}-image seeded sample of data/splits/dev.txt; seed={seed}"

    rows: list[dict[str, str]] = []
    if "element" in studies:
        pairs = element_configs(load_pipeline_config(config_path))
        rows += _run_configs(
            pairs, image_dir, annotation_dir, selected_ids,
            method="opening",
            note=f"structuring-element study; {scope}",
            seed=seed, author=author, log_path=log_path, runs_dir=runs_dir,
            workers=workers,
        )
    if "order" in studies:
        pairs = order_configs(load_pipeline_config(order_reference_path))
        rows += _run_configs(
            pairs, image_dir, annotation_dir, selected_ids,
            method="open_close_order",
            note=(
                f"Ablation 4; reference {Path(order_reference_path).name}; "
                "disk opening 3, disk closing 5; " + scope
            ),
            seed=seed, author=author, log_path=log_path, runs_dir=runs_dir,
            workers=workers,
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Run the structuring-element study and/or Ablation 4 on dev."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--study", default="element", help="element, order or all")
    parser.add_argument("--image-dir", required=True, help="trainval image folder")
    parser.add_argument("--annotation-dir", required=True, help="trainval XML folder")
    parser.add_argument("--ids-file", default="data/splits/dev.txt")
    parser.add_argument(
        "--sample-size", type=int,
        help="seeded N-image dev sample (smoke test); default: the full dev set",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--author", required=True, help="your GitHub username")
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--runs-dir", default="experiments/runs")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    if Path(args.ids_file).name != "dev.txt":
        parser.error("morphology studies use the dev split only (data/splits/dev.txt)")
    run_study(
        args.image_dir,
        args.annotation_dir,
        read_ids_file(args.ids_file),
        sample_size=args.sample_size,
        seed=args.seed,
        author=args.author,
        log_path=args.log,
        study=args.study,
        runs_dir=args.runs_dir,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
