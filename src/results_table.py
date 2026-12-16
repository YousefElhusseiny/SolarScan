"""Build a Markdown results table from runs logged in ``experiments/experiment_log.csv``.

Each table row is one logged run, picked by its ``run_id`` (exact) or by its
``pipeline`` name (the last run of that pipeline in the log). Nothing is re-run: the
table only reads metrics that are already logged, so it always matches the log.

Pipeline A vs the baselines (Phase 4 report table):

    python -m src.results_table \\
        --row "Baseline 1 — threshold 127=2026-11-26-baseline_trivial" \\
        --row "Baseline 2 — Otsu + 3×3 opening=2026-11-26-baseline_simple" \\
        --row "Pipeline A=2026-12-14-pipeline_a-threshold-otsu" \\
        --out report/tables/pipeline_a_vs_baselines.md

``--row LABEL=KEY`` sets the label shown in the table; ``KEY`` alone uses the key.
"""

import argparse
import csv
import re
from collections.abc import Sequence
from pathlib import Path

COLUMNS = (
    ("Box-union IoU (mean ± std)", None),
    ("F1 @ 0.3", "f1_iou0.3"),
    ("Precision @ 0.3", "precision_iou0.3"),
    ("Recall @ 0.3", "recall_iou0.3"),
    ("F1 @ 0.5", "f1_iou0.5"),
    ("Count error", "count_error_mean"),
    ("Time / image (s)", "time_per_image_s"),
    ("Images", None),
)


def read_log(path: str | Path) -> list[dict[str, str]]:
    """Read every row of the experiment log."""
    log_path = Path(path)
    if not log_path.is_file():
        raise FileNotFoundError(f"experiment log does not exist: {log_path}")
    with log_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def find_run(rows: Sequence[dict[str, str]], key: str) -> dict[str, str]:
    """Return ``{metric_name: value, ...}`` for the run named by ``key``.

    ``key`` is matched against ``run_id`` first; otherwise it is a pipeline name and the
    last run logged for that pipeline is used. The result also carries ``run_id`` and
    ``notes``.
    """
    run_rows = [row for row in rows if row["run_id"] == key]
    if not run_rows:
        run_ids = [row["run_id"] for row in rows if row["pipeline"] == key]
        if not run_ids:
            raise KeyError(f"no run_id or pipeline named {key!r} in the experiment log")
        run_rows = [row for row in rows if row["run_id"] == run_ids[-1]]
    metrics = {row["metric_name"]: row["metric_value_dev"] for row in run_rows}
    metrics["run_id"] = run_rows[0]["run_id"]
    metrics["notes"] = run_rows[0]["notes"]
    return metrics


def _image_count(notes: str) -> str:
    match = re.search(r"(\d[\d,]*)[- ]images?", notes)
    return f"{int(match.group(1).replace(',', '')):,}" if match else "?"


def _cell(metrics: dict[str, str], header: str, metric: str | None) -> str:
    if header.startswith("Box-union IoU"):
        mean = metrics.get("box_union_iou_mean")
        std = metrics.get("box_union_iou_std")
        return "—" if mean is None else f"{float(mean):.3f} ± {float(std or 0):.3f}"
    if header == "Images":
        return _image_count(metrics.get("notes", ""))
    value = metrics.get(metric)
    if value is None:
        return "—"
    if metric == "count_error_mean":
        return f"{float(value):,.1f}"
    if metric == "time_per_image_s":
        return f"{float(value):.2f}"
    return f"{float(value):.3f}"


def markdown_table(
    rows: Sequence[dict[str, str]], selection: Sequence[tuple[str, str]]
) -> str:
    """Render the selected runs as a Markdown table, one line per run."""
    if not selection:
        raise ValueError("select at least one run")
    header = ["Pipeline", *(name for name, _ in COLUMNS), "run_id"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, key in selection:
        metrics = find_run(rows, key)
        cells = [label, *(_cell(metrics, name, m) for name, m in COLUMNS),
                 f"`{metrics['run_id']}`"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def parse_row(spec: str) -> tuple[str, str]:
    """Split ``LABEL=KEY`` (or a bare ``KEY``) into ``(label, key)``."""
    label, sep, key = spec.rpartition("=")
    if not sep:
        return spec, spec
    if not label.strip() or not key.strip():
        raise ValueError(f"row must be LABEL=KEY or KEY, got {spec!r}")
    return label.strip(), key.strip()


def main(argv: Sequence[str] | None = None) -> int:
    """Print (and optionally save) a Markdown table of logged runs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--row", action="append", required=True,
                        help="LABEL=RUN_ID_OR_PIPELINE; repeat for each table row")
    parser.add_argument("--log", default="experiments/experiment_log.csv")
    parser.add_argument("--out", help="also write the table to this Markdown file")
    args = parser.parse_args(argv)

    table = markdown_table(read_log(args.log), [parse_row(spec) for spec in args.row])
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
    print(table, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
