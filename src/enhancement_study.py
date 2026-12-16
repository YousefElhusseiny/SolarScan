"""Enhancement comparison study for Pipeline A (Member 3, Phase 4).

Compares five enhancement methods on the full development split.
Each variant replaces Pipeline A's contrast-stretch operation while
keeping Gaussian filtering and all subsequent pipeline stages unchanged.

Run from the repository root:
    python -m src.enhancement_study \
        --image-dir <trainval JPEGImages> \
        --annotation-dir <trainval Annotations> \
        --author YousefElhusseiny --workers 2

Smoke test only:
    Add --sample-size 20

Results:
    experiments/figures/enhancement_comparison/
    experiments/runs/<run_id>/
    experiments/experiment_log.csv
"""

import argparse
import copy
import datetime as dt
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

from src.config import load_pipeline_config
from src.data import load_image
from src.enhancement import (
    clahe,
    contrast_stretch,
    flatten_background,
    gamma_correction,
    histogram_equalization,
)
from src.evaluate import evaluate_dataset, read_ids_file, write_evaluation
from src.run_baselines import append_log, summary_rows

# Configure the non-interactive backend before importing pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


METHODS = (
    "contrast_stretch",
    "gamma",
    "histogram_equalization",
    "clahe",
    "flatten_background",
)

DEFAULT_CONFIG = Path("configs/pipeline_a.yaml")

IMAGE_SUFFIXES = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
)


def enhancement_configs(
    base_config,
    gamma_value=0.8,
    clahe_clip=2.0,
    clahe_tiles=8,
    background_ksize=51,
):
    """Build five Pipeline A variants, changing enhancement only."""

    configs = []

    original_ops = copy.deepcopy(
        base_config.get("enhancement", [])
    )

    contrast_index = next(
        (
            i
            for i, op in enumerate(original_ops)
            if op.get("op") == "contrast_stretch"
        ),
        None,
    )

    if contrast_index is None:
        raise ValueError(
            "Pipeline A must contain a contrast_stretch operation"
        )

    replacements = {
        "contrast_stretch": original_ops[contrast_index],

        "gamma": {
            "op": "gamma",
            "gamma": gamma_value,
        },

        "histogram_equalization": {
            "op": "histogram_equalization",
        },

        "clahe": {
            "op": "clahe",
            "clip": clahe_clip,
            "tiles": (clahe_tiles, clahe_tiles),
        },

        "flatten_background": {
            "op": "flatten_background",
            "ksize": background_ksize,
        },
    }

    for method in METHODS:

        config = copy.deepcopy(base_config)

        ops = copy.deepcopy(original_ops)

        ops[contrast_index] = replacements[method]

        config["enhancement"] = ops

        config["name"] = (
            f"pipeline_a-enhancement-{method}"
        )

        configs.append((method, config))

    return configs


def enhance_image(image, method, config):
    """Apply one enhancement method for visualization."""

    if method == "contrast_stretch":

        return contrast_stretch(
            image,
            config["low_pct"],
            config["high_pct"],
        )

    if method == "gamma":

        return gamma_correction(
            image,
            config["gamma"],
        )

    if method == "histogram_equalization":

        return histogram_equalization(image)

    if method == "clahe":

        return clahe(
            image,
            config["clip"],
            config["tiles"],
        )

    if method == "flatten_background":

        return flatten_background(
            image,
            config["ksize"],
        )

    raise ValueError(
        f"Unknown enhancement method: {method}"
    )


def save_comparison_figure(
    original,
    enhanced,
    method,
    image_id,
    output_dir,
):
    """Save before/after images and their histograms."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
    )

    axes[0, 0].imshow(
        original,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    axes[0, 0].set_title("Original Image")

    axes[0, 1].imshow(
        enhanced,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    axes[0, 1].set_title(
        f"After {method}"
    )

    axes[1, 0].hist(
        original.ravel(),
        bins=256,
        range=(0, 256),
    )

    axes[1, 0].set_title(
        "Original Histogram"
    )

    axes[1, 0].set_xlim(0, 255)

    axes[1, 1].hist(
        enhanced.ravel(),
        bins=256,
        range=(0, 256),
    )

    axes[1, 1].set_title(
        f"{method} Histogram"
    )

    axes[1, 1].set_xlim(0, 255)

    for axis in axes.flat:

        axis.set_xticks(
            [0, 64, 128, 192, 255]
        )

    fig.suptitle(
        f"Enhancement Comparison - {image_id}"
    )

    fig.tight_layout()

    output_path = (
        output_dir / f"{method}_{image_id}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def _evaluate(job):
    """Evaluate one enhancement configuration."""

    image_dir, annotation_dir, method, config, ids = job

    start = time.perf_counter()

    summary = evaluate_dataset(
        image_dir,
        annotation_dir,
        config,
        ids=ids,
    )

    elapsed = (
        time.perf_counter() - start
    )

    return (
        method,
        config,
        summary,
        elapsed,
    )


def run_study(
    image_dir,
    annotation_dir,
    *,
    author,
    ids,
    config_path=DEFAULT_CONFIG,
    sample_size=None,
    workers=1,
    gamma_value=0.8,
    clahe_clip=2.0,
    clahe_tiles=8,
    background_ksize=51,
    figure_image_id=None,
    figures_dir="experiments/figures/enhancement_comparison",
    runs_dir="experiments/runs",
    log_path="experiments/experiment_log.csv",
):
    """Run the enhancement comparison study on development images."""

    if not author.strip():

        raise ValueError(
            "author must be a GitHub username"
        )

    if not ids:

        raise ValueError(
            "Development IDs cannot be empty"
        )

    if sample_size is None and len(ids) != 3150:

        raise ValueError(
            f"Expected 3150 dev images, received {len(ids)}"
        )

    if sample_size is not None:

        if not 1 <= sample_size <= len(ids):

            raise ValueError(
                "Invalid sample size"
            )

        rng = np.random.default_rng(0)

        ids = sorted(
            rng.choice(
                ids,
                size=sample_size,
                replace=False,
            ).tolist()
        )

    if workers < 1:

        raise ValueError(
            "workers must be positive"
        )

    base_config = load_pipeline_config(
        config_path
    )

    configs = enhancement_configs(
        base_config,
        gamma_value=gamma_value,
        clahe_clip=clahe_clip,
        clahe_tiles=clahe_tiles,
        background_ksize=background_ksize,
    )

    if figure_image_id is None:

        figure_image_id = ids[0]

    image_dir = Path(image_dir)

    image_path = next(
        (
            image_dir / f"{figure_image_id}{suffix}"
            for suffix in IMAGE_SUFFIXES
            if (
                image_dir / f"{figure_image_id}{suffix}"
            ).is_file()
        ),
        None,
    )

    if image_path is None:

        raise FileNotFoundError(
            f"Figure image not found: {figure_image_id}"
        )

    original = load_image(image_path)

    figure_dir = Path(figures_dir)

    # Generate comparison figures.

    for method, config in configs:

        params = next(
            op
            for op in config["enhancement"]
            if op["op"] == method
        )

        enhanced = enhance_image(
            original,
            method,
            params,
        )

        save_comparison_figure(
            original,
            enhanced,
            method,
            figure_image_id,
            figure_dir,
        )

        print(
            f"Figure saved: {method}"
        )

    # Prepare evaluation jobs.

    jobs = [
        (
            str(image_dir),
            str(annotation_dir),
            method,
            config,
            list(ids),
        )
        for method, config in configs
    ]

    # Run evaluations.

    if workers == 1:

        results = [
            _evaluate(job)
            for job in jobs
        ]

    else:

        with ProcessPoolExecutor(
            max_workers=workers
        ) as pool:

            results = list(
                pool.map(_evaluate, jobs)
            )

    date = dt.date.today().isoformat()

    # Save evaluation results and experiment logs.

    for method, config, summary, elapsed in results:

        run_id = (
            f"{date}-{config['name']}"
        )

        write_evaluation(
            Path(runs_dir) / run_id,
            summary,
        )

        rows = summary_rows(
            summary,
            config,
            run_id=run_id,
            author=author,
            date=date,
            time_s=elapsed,
        )

        for row in rows:

            row["stage"] = "enhancement"

            row["method"] = method

            run_type = (
                "FULL DEV RESULTS"
                if sample_size is None
                else "SMOKE TEST - NOT FINAL RESULTS"
            )

            row["notes"] = (
                f"Enhancement comparison; {run_type}; "
                f"{summary.image_count} dev images; "
                f"figure={figure_image_id}; "
                f"worst={summary.worst_image_id}"
            )

        append_log(
            log_path,
            rows,
        )

        print(
            f"{method:<25} "
            f"IoU={summary.mean_iou:.4f} "
            f"F1@0.3={summary.detection_at_0_3['f1']:.4f} "
            f"Count Error={summary.mean_count_error:.2f} "
            f"Time={elapsed:.1f}s"
        )

    print(
        "\nEnhancement study completed."
    )

    print(
        f"Figures: {figures_dir}"
    )

    print(
        f"Runs: {runs_dir}"
    )

    print(
        f"Log: {log_path}"
    )


def main(argv=None):

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--image-dir",
        required=True,
    )

    parser.add_argument(
        "--annotation-dir",
        required=True,
    )

    parser.add_argument(
        "--author",
        required=True,
    )

    parser.add_argument(
        "--ids-file",
        default="data/splits/dev.txt",
    )

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
    )

    parser.add_argument(
        "--sample-size",
        type=int,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--clahe-clip",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--clahe-tiles",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--background-ksize",
        type=int,
        default=51,
    )

    parser.add_argument(
        "--figure-image-id",
    )

    parser.add_argument(
        "--figures-dir",
        default="experiments/figures/enhancement_comparison",
    )

    parser.add_argument(
        "--runs-dir",
        default="experiments/runs",
    )

    parser.add_argument(
        "--log",
        default="experiments/experiment_log.csv",
    )

    args = parser.parse_args(argv)

    if Path(args.ids_file).name != "dev.txt":

        parser.error(
            "Only the development split is allowed."
        )

    ids = read_ids_file(
        args.ids_file
    )

    run_study(
        args.image_dir,
        args.annotation_dir,
        author=args.author,
        ids=ids,
        config_path=args.config,
        sample_size=args.sample_size,
        workers=args.workers,
        gamma_value=args.gamma,
        clahe_clip=args.clahe_clip,
        clahe_tiles=args.clahe_tiles,
        background_ksize=args.background_ksize,
        figure_image_id=args.figure_image_id,
        figures_dir=args.figures_dir,
        runs_dir=args.runs_dir,
        log_path=args.log,
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
