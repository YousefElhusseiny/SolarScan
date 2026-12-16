"""Tests for the dev-only structuring-element study."""

import csv

import cv2
import numpy as np
import pytest

from src.morphology_study import (
    element_configs,
    order_configs,
    run_study,
    select_dev_sample,
)


def test_select_dev_sample_is_seeded_sorted_and_sized():
    ids = [f"cell-{index:02d}" for index in range(10)]

    first = select_dev_sample(ids, sample_size=4, seed=7)

    assert first == select_dev_sample(ids, sample_size=4, seed=7)
    assert first == sorted(first)
    assert len(first) == len(set(first)) == 4


@pytest.mark.parametrize("sample_size", [0, -1, 11, True])
def test_select_dev_sample_rejects_invalid_size(sample_size):
    with pytest.raises(ValueError, match="sample_size"):
        select_dev_sample(["a", "b"], sample_size=sample_size, seed=0)


def test_select_dev_sample_rejects_negative_seed():
    with pytest.raises(ValueError, match="seed"):
        select_dev_sample(["a", "b"], sample_size=1, seed=-1)


def test_run_study_logs_all_six_configurations(tmp_path, capsys):
    image_dir = tmp_path / "images"
    annotation_dir = tmp_path / "annotations"
    image_dir.mkdir()
    annotation_dir.mkdir()
    for image_id in ("cell-a", "cell-b"):
        image = np.full((32, 32), 180, dtype=np.uint8)
        image[10:20, 10:20] = 40
        assert cv2.imwrite(str(image_dir / f"{image_id}.png"), image)
        (annotation_dir / f"{image_id}.xml").write_text(
            "<annotation><object><name>crack</name><bndbox>"
            "<xmin>11</xmin><ymin>11</ymin><xmax>20</xmax><ymax>20</ymax>"
            "</bndbox></object></annotation>",
            encoding="utf-8",
        )

    log_path = tmp_path / "experiment_log.csv"
    rows = run_study(
        image_dir,
        annotation_dir,
        ["cell-a", "cell-b"],
        sample_size=1,
        seed=3,
        author="tester",
        log_path=log_path,
    )

    with log_path.open(newline="", encoding="utf-8") as log_file:
        saved_rows = list(csv.DictReader(log_file))
    configurations = {
        (row["params"], row["run_id"])
        for row in saved_rows
        if row["metric_name"] == "box_union_iou_mean"
    }
    assert len(rows) == len(saved_rows) == 6 * 8
    assert len(configurations) == 6
    assert {row["stage"] for row in saved_rows} == {"morphology"}
    assert {row["method"] for row in saved_rows} == {"opening"}
    assert all("seed=3" in row["notes"] for row in saved_rows)
    assert "opening square/3" in capsys.readouterr().out


def _write_dataset(tmp_path, ids):
    image_dir = tmp_path / "images"
    annotation_dir = tmp_path / "annotations"
    image_dir.mkdir()
    annotation_dir.mkdir()
    for image_id in ids:
        image = np.full((32, 32), 180, dtype=np.uint8)
        image[10:20, 10:20] = 40
        assert cv2.imwrite(str(image_dir / f"{image_id}.png"), image)
        (annotation_dir / f"{image_id}.xml").write_text(
            "<annotation><object><name>crack</name><bndbox>"
            "<xmin>11</xmin><ymin>11</ymin><xmax>20</xmax><ymax>20</ymax>"
            "</bndbox></object></annotation>",
            encoding="utf-8",
        )
    return image_dir, annotation_dir


def _read_log(path):
    with path.open(newline="", encoding="utf-8") as log_file:
        return list(csv.DictReader(log_file))


def test_run_study_defaults_to_every_dev_id(tmp_path):
    ids = ["cell-a", "cell-b", "cell-c"]
    image_dir, annotation_dir = _write_dataset(tmp_path, ids)
    log_path = tmp_path / "experiment_log.csv"

    run_study(image_dir, annotation_dir, ids, author="tester", log_path=log_path)

    rows = _read_log(log_path)
    assert len(rows) == 6 * 8
    assert all("3 images" in row["notes"] for row in rows)
    assert all("full data/splits/dev.txt" in row["notes"] for row in rows)
    assert len({row["pipeline"] for row in rows}) == 6


def test_element_configs_change_only_the_opening():
    base = {"name": "baseline_simple", "segmentation": {"method": "otsu"},
            "morphology": [{"op": "opening", "shape": "square", "size": 3}]}

    pairs = element_configs(base)

    assert [variant for variant, _ in pairs] == [
        f"opening {shape}/{size}" for shape in ("square", "disk") for size in (3, 5, 7)
    ]
    for _, config in pairs:
        assert config["segmentation"] == base["segmentation"]
        assert len(config["morphology"]) == 1
    assert base["morphology"] == [{"op": "opening", "shape": "square", "size": 3}]


def test_element_configs_require_baseline_simple():
    with pytest.raises(ValueError, match="baseline_simple"):
        element_configs({"name": "pipeline_a"})


def test_order_configs_swap_only_the_order():
    reference = {"name": "pipeline_a", "segmentation": {"method": "otsu"},
                 "morphology": [{"op": "opening", "shape": "square", "size": 3}]}

    (open_close_name, open_close), (close_open_name, close_open) = order_configs(reference)

    assert open_close_name == "order open_close"
    assert close_open_name == "order close_open"
    assert [op["op"] for op in open_close["morphology"]] == ["opening", "closing"]
    assert [op["op"] for op in close_open["morphology"]] == ["closing", "opening"]
    assert open_close["morphology"] == close_open["morphology"][::-1]
    assert open_close["name"] == "pipeline_a-order-open_close"
    assert open_close["segmentation"] == close_open["segmentation"] == {"method": "otsu"}


def test_run_study_order_logs_ablation_4_and_writes_runs(tmp_path):
    ids = ["cell-a", "cell-b"]
    image_dir, annotation_dir = _write_dataset(tmp_path, ids)
    log_path = tmp_path / "experiment_log.csv"
    runs_dir = tmp_path / "runs"

    rows = run_study(
        image_dir, annotation_dir, ids, author="tester", log_path=log_path,
        study="order", runs_dir=runs_dir,
    )

    assert len(rows) == 2 * 8
    assert {row["method"] for row in rows} == {"open_close_order"}
    assert {row["pipeline"] for row in rows} == {
        "pipeline_a-order-open_close", "pipeline_a-order-close_open",
    }
    assert all("Ablation 4" in row["notes"] for row in rows)
    assert len(list(runs_dir.glob("*/per_image.csv"))) == 2


def test_run_study_all_runs_both_studies_in_parallel(tmp_path):
    ids = ["cell-a", "cell-b"]
    image_dir, annotation_dir = _write_dataset(tmp_path, ids)

    rows = run_study(
        image_dir, annotation_dir, ids, author="tester",
        log_path=tmp_path / "log.csv", study="all", workers=2,
    )

    assert len({row["run_id"] for row in rows}) == 6 + 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"study": "size"}, "unknown study"), ({"workers": 0}, "workers"),
     ({"author": " "}, "author")],
)
def test_run_study_rejects_bad_arguments(tmp_path, kwargs, message):
    arguments = {"author": "tester", "log_path": tmp_path / "log.csv", **kwargs}
    with pytest.raises(ValueError, match=message):
        run_study(tmp_path, tmp_path, ["a"], **arguments)
