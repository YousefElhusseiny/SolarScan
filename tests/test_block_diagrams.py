"""Tests for the pipeline block diagrams."""

import shutil

import pytest

from src.block_diagrams import describe_op, pipeline_blocks, render, to_dot
from src.config import load_pipeline_config


def test_describe_op_lists_parameters():
    assert describe_op({"op": "opening", "shape": "disk", "size": 3}) == (
        "opening(shape=disk, size=3)"
    )
    assert describe_op({"op": "fill_holes"}) == "fill_holes"


def test_blocks_follow_run_order_and_types():
    config = load_pipeline_config("configs/pipeline_c.yaml")

    blocks = pipeline_blocks(config)

    assert [stage for stage, _, _ in blocks] == [
        "input", "enhancement", "frequency", "segmentation", "morphology",
        "measurement", "decision",
    ]
    types = {stage: out for stage, _, out in blocks}
    assert types["frequency"] == "uint8 (H, W)"
    assert types["segmentation"] == types["morphology"] == "bool (H, W)"
    assert types["measurement"] == "boxes, count, area %"


def test_blocks_skip_missing_stages():
    config = load_pipeline_config("configs/baseline_simple.yaml")

    stages = [stage for stage, _, _ in pipeline_blocks(config)]

    assert stages == ["input", "segmentation", "morphology", "measurement"]


def test_blocks_need_segmentation():
    with pytest.raises(ValueError, match="segmentation"):
        pipeline_blocks({"name": "broken"})


def test_dot_has_one_edge_per_block():
    config = load_pipeline_config("configs/pipeline_a.yaml")

    dot = to_dot(config)

    assert dot.startswith("digraph")
    assert dot.count("->") == len(pipeline_blocks(config))
    assert "gaussian(ksize=5, sigma=1)" in dot


@pytest.mark.skipif(shutil.which("dot") is None, reason="Graphviz not installed")
def test_render_writes_svg_and_png(tmp_path):
    written = render(["configs/pipeline_b.yaml"], tmp_path)

    assert written == [tmp_path / "pipeline_b.svg"]
    assert (tmp_path / "pipeline_b.png").stat().st_size > 0
