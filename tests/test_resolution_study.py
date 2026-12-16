"""Tests for the dev-only resolution and gray-level study."""

import csv

import cv2
import numpy as np
import pytest

from src.data import downsample
from src.pipeline import run
from src.resolution_study import (
    ReducedRunner,
    run_study,
    upsample_mask,
    upscale_boxes,
    variant_name,
)

OTSU = {"name": "otsu", "segmentation": {"method": "otsu", "dark_objects": True}}


def test_upsample_mask_repeats_each_pixel_over_its_block():
    mask = np.array([[True, False], [False, True]])

    result = upsample_mask(mask, (4, 4))

    np.testing.assert_array_equal(
        result,
        [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
    )
    assert result.dtype == np.bool_


def test_upsample_mask_handles_odd_sizes_and_inverts_downsample():
    image = np.arange(35, dtype=np.uint8).reshape(5, 7)
    reduced = downsample(image, 2)                       # (2, 3)

    up = upsample_mask(reduced > 10, image.shape)

    assert up.shape == image.shape
    # Every full pixel takes the value of the reduced pixel that sampled its block.
    np.testing.assert_array_equal(downsample(up.astype(np.uint8), 2), reduced > 10)


def test_upscale_boxes_cover_the_full_resolution_pixels():
    assert upscale_boxes([(0, 0, 0, 0), (1, 2, 3, 3)], (4, 4), (8, 8)) == [
        (0, 0, 1, 1),
        (2, 4, 7, 7),
    ]


def test_upscaled_boxes_match_boxes_of_the_upsampled_mask():
    image = np.full((40, 40), 200, dtype=np.uint8)
    image[9:21, 5:13] = 20
    image[30:35, 25:39] = 20

    result = ReducedRunner(factor=2)(image, OTSU)
    from_mask = run(np.where(result.mask, 0, 255).astype(np.uint8), OTSU).boxes

    assert result.mask.shape == image.shape
    assert sorted(result.boxes) == sorted(from_mask)


def test_full_256_runner_is_the_plain_pipeline():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (24, 24), dtype=np.uint8)

    plain, reduced = run(image, OTSU), ReducedRunner()(image, OTSU)

    np.testing.assert_array_equal(plain.mask, reduced.mask)
    assert plain.boxes == reduced.boxes


def test_runner_quantizes_before_running():
    image = np.array([[125, 126, 127, 128, 129, 130]] * 2, dtype=np.uint8)
    config = {"segmentation": {"method": "global", "threshold": 126}}

    full = ReducedRunner(levels=256)(image, config).mask
    coarse = ReducedRunner(levels=64)(image, config).mask

    np.testing.assert_array_equal(full[0], [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(coarse[0], [1, 1, 1, 0, 0, 0])   # 127 -> 124 <= 126


@pytest.mark.parametrize(
    ("factor", "levels", "name"),
    [(1, 256, "full-256"), (2, 64, "half-64"), (4, 256, "1of4-256")],
)
def test_variant_name(factor, levels, name):
    assert variant_name(factor, levels) == name


def test_run_study_logs_four_variants_per_config(tmp_path, capsys):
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
        image_dir, annotation_dir, ["cell-a", "cell-b"],
        author="tester", log_path=log_path, runs_dir=tmp_path / "runs",
    )

    with log_path.open(newline="", encoding="utf-8") as fh:
        saved = list(csv.DictReader(fh))
    assert len(rows) == len(saved) == 2 * 4 * 8
    assert {row["method"] for row in saved} == {"full-256", "half-256", "full-64", "half-64"}
    assert {row["stage"] for row in saved} == {"data"}
    assert "baseline_simple-half-64" in {row["pipeline"] for row in saved}
    # A clean 10x10 dark square is found exactly at every resolution and gray level.
    ious = [
        float(r["metric_value_dev"])
        for r in saved
        if r["metric_name"] == "box_union_iou_mean"
    ]
    assert ious == pytest.approx([1.0] * 8)
    assert len(list((tmp_path / "runs").glob("*/summary.json"))) == 8
    assert "baseline_trivial-full-256" in capsys.readouterr().out


def test_run_study_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="author"):
        run_study(tmp_path, tmp_path, ["a"], author="", log_path=tmp_path / "l.csv")
    with pytest.raises(ValueError, match="workers"):
        run_study(tmp_path, tmp_path, ["a"], author="t", log_path=tmp_path / "l.csv",
                  workers=0)
    with pytest.raises(ValueError, match="no image IDs"):
        run_study(tmp_path, tmp_path, [], author="t", log_path=tmp_path / "l.csv")
