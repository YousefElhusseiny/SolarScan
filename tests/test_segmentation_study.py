"""Tests for the dev-only segmentation studies."""

import csv

import cv2
import numpy as np
import pytest

from src.config import load_pipeline_config
from src.segmentation_study import STUDIES, main, run_studies, study_configs


def test_study_configs_change_only_the_segmentation_section():
    reference = load_pipeline_config("configs/pipeline_a.yaml")

    pairs = study_configs("threshold", reference)

    assert [variant for variant, _ in pairs] == [
        f"threshold/{name}" for name in STUDIES["threshold"]
    ]
    for _, config in pairs:
        for key in reference:
            if key not in ("segmentation", "name"):
                assert config[key] == reference[key]
    assert len({config["name"] for _, config in pairs}) == len(pairs)
    assert reference["segmentation"]["method"] == "otsu"  # reference left untouched


def test_study_configs_all_covers_both_studies():
    reference = load_pipeline_config("configs/pipeline_a.yaml")

    variants = [variant for variant, _ in study_configs("all", reference)]

    assert len(variants) == sum(len(group) for group in STUDIES.values())
    assert "detector/sobel" in variants and "threshold/otsu" in variants


def test_study_configs_rejects_unknown_study():
    with pytest.raises(ValueError, match="unknown study"):
        study_configs("colour", {"name": "x"})


def _write_cells(tmp_path):
    image_dir = tmp_path / "images"
    annotation_dir = tmp_path / "annotations"
    image_dir.mkdir()
    annotation_dir.mkdir()
    for image_id in ("cell-a", "cell-b"):
        image = np.full((64, 64), 180, dtype=np.uint8)
        image[20:44, 30:33] = 40  # a dark vertical crack
        assert cv2.imwrite(str(image_dir / f"{image_id}.png"), image)
        (annotation_dir / f"{image_id}.xml").write_text(
            "<annotation><object><name>crack</name><bndbox>"
            "<xmin>31</xmin><ymin>21</ymin><xmax>33</xmax><ymax>44</ymax>"
            "</bndbox></object></annotation>",
            encoding="utf-8",
        )
    return image_dir, annotation_dir


def test_run_studies_logs_every_variant(tmp_path, capsys):
    image_dir, annotation_dir = _write_cells(tmp_path)
    log_path = tmp_path / "experiment_log.csv"

    rows = run_studies(
        image_dir,
        annotation_dir,
        ["cell-a", "cell-b"],
        study="detector",
        author="tester",
        log_path=log_path,
        runs_dir=tmp_path / "runs",
    )

    with log_path.open(newline="", encoding="utf-8") as log_file:
        saved = list(csv.DictReader(log_file))
    n_variants = len(STUDIES["detector"])
    assert len(rows) == len(saved) == n_variants * 8
    assert {row["stage"] for row in saved} == {"segmentation"}
    assert {row["method"] for row in saved} == set(STUDIES["detector"])
    assert len({row["run_id"] for row in saved}) == n_variants
    assert len(list((tmp_path / "runs").iterdir())) == n_variants
    assert "detector/sobel" in capsys.readouterr().out


def test_run_studies_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="author"):
        run_studies(tmp_path, tmp_path, ["a"], study="threshold", author=" ",
                    log_path=tmp_path / "log.csv")
    with pytest.raises(ValueError, match="no image IDs"):
        run_studies(tmp_path, tmp_path, [], study="threshold", author="me",
                    log_path=tmp_path / "log.csv")
    with pytest.raises(ValueError, match="workers"):
        run_studies(tmp_path, tmp_path, ["a"], study="threshold", author="me",
                    log_path=tmp_path / "log.csv", workers=0)


def test_main_refuses_the_test_split(tmp_path):
    with pytest.raises(SystemExit):
        main([
            "--image-dir", str(tmp_path), "--annotation-dir", str(tmp_path),
            "--author", "me", "--ids-file", "data/splits/test.txt",
        ])
