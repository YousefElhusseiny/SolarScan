"""Tests for the Markdown results table built from the experiment log."""

import pytest

from src.results_table import find_run, main, markdown_table, parse_row, read_log
from src.run_baselines import append_log


def _rows(run_id, pipeline, iou, f1, count_error, images=3150):
    metrics = {
        "box_union_iou_mean": iou, "box_union_iou_std": 0.1, "f1_iou0.3": f1,
        "precision_iou0.3": f1 / 2, "recall_iou0.3": 0.2, "f1_iou0.5": f1 / 3,
        "count_error_mean": count_error, "time_per_image_s": 0.05,
    }
    return [
        {"run_id": run_id, "date": "2026-12-16", "author": "t", "pipeline": pipeline,
         "stage": "full", "method": "otsu", "params": "{}", "seed": "0", "time_s": "1",
         "metric_name": name, "metric_value_dev": f"{value:.4f}",
         "notes": f"dev split, {images} images; worst img1"}
        for name, value in metrics.items()
    ]


@pytest.fixture
def log_path(tmp_path):
    path = tmp_path / "experiment_log.csv"
    append_log(path, _rows("r1", "baseline_simple", 0.273, 0.008, 93.0))
    append_log(path, _rows("r2", "pipeline_a", 0.25, 0.010, 60.0, images=20))
    append_log(path, _rows("r3", "pipeline_a", 0.30, 0.013, 1051.7))
    return path


def test_find_run_by_run_id_and_by_latest_pipeline(log_path):
    rows = read_log(log_path)

    assert find_run(rows, "r2")["box_union_iou_mean"] == "0.2500"
    assert find_run(rows, "pipeline_a")["run_id"] == "r3"
    with pytest.raises(KeyError, match="nothing"):
        find_run(rows, "nothing")


def test_markdown_table_formats_each_selected_run(log_path):
    table = markdown_table(
        read_log(log_path), [("Baseline 2", "r1"), ("Pipeline A", "pipeline_a")]
    )

    lines = table.splitlines()
    assert len(lines) == 4
    assert lines[2].startswith("| Baseline 2 | 0.273 ± 0.100 | 0.008 | 0.004 |")
    assert "93.0" in lines[2] and "3,150" in lines[2] and "`r1`" in lines[2]
    assert "1,051.7" in lines[3] and "`r3`" in lines[3]


@pytest.mark.parametrize(
    ("spec", "expected"),
    [("A=r1", ("A", "r1")), ("r1", ("r1", "r1")), ("x = y=r2", ("x = y", "r2"))],
)
def test_parse_row(spec, expected):
    assert parse_row(spec) == expected


def test_parse_row_rejects_empty_parts():
    with pytest.raises(ValueError):
        parse_row("=r1")


def test_main_writes_the_table(log_path, tmp_path, capsys):
    out = tmp_path / "tables" / "t.md"

    assert main(["--log", str(log_path), "--row", "B2=r1", "--out", str(out)]) == 0

    assert out.read_text(encoding="utf-8") == capsys.readouterr().out
