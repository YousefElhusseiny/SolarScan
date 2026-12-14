"""Draw the block diagram of each pipeline from its YAML config (Phase 4, report figure).

Each diagram shows the stages in the order ``pipeline.run`` executes them, every
operation with its parameters (values for 1024-px cells; ``reference_width`` scales
them per image), and the array type on every arrow.

Run from the repository root (needs Graphviz ``dot`` on the PATH):

    python -m src.block_diagrams --out report/figures

writes ``pipeline_a.{dot,svg,png}`` and the same for B and C. The diagram is generated
from the config, so it always matches the code that runs.
"""

import argparse
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from src.config import load_pipeline_config

DEFAULT_CONFIGS = ("configs/pipeline_a.yaml", "configs/pipeline_b.yaml",
                   "configs/pipeline_c.yaml")

# Stage order and the type each stage hands to the next (see pipeline.run).
IMAGE_STAGES = ("enhancement", "restoration", "frequency")
STAGE_TITLES = {
    "enhancement": "Enhancement",
    "restoration": "Restoration",
    "frequency": "Frequency domain",
    "segmentation": "Segmentation",
    "morphology": "Morphology",
    "measurement": "Measurement",
    "decision": "Decision",
}
STAGE_COLOURS = {
    "input": "#E8E8E8",
    "enhancement": "#DCEBFA",
    "restoration": "#DCEBFA",
    "frequency": "#E6E0F8",
    "segmentation": "#FCE8D2",
    "morphology": "#DFF2E1",
    "measurement": "#F5F5F5",
    "decision": "#F5F5F5",
}
UINT8 = "uint8 (H, W)"
BOOL = "bool (H, W)"


def _format_value(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def describe_op(op: dict) -> str:
    """One line for one operation: its name and its parameters."""
    params = ", ".join(f"{k}={_format_value(v)}" for k, v in op.items() if k != "op")
    return f"{op['op']}({params})" if params else str(op["op"])


def stage_lines(stage: str, section) -> list[str]:
    """Text lines describing one config section."""
    if isinstance(section, list):
        return [describe_op(op) for op in section]
    if stage == "segmentation":
        method = section.get("method", "?")
        rest = ", ".join(
            f"{k}={_format_value(v)}" for k, v in section.items() if k != "method"
        )
        return [f"{method}({rest})" if rest else method]
    return [f"{k} = {_format_value(v)}" for k, v in section.items()]


def pipeline_blocks(config: dict) -> list[tuple[str, list[str], str]]:
    """Return ``(stage, lines, output type)`` for every stage the config uses, in order.

    The first block is the input image; stages missing from the config are skipped,
    exactly as ``pipeline.run`` skips them.
    """
    blocks = [("input", ["load_image: EL cell, grayscale"], UINT8)]
    for stage in IMAGE_STAGES:
        if config.get(stage):
            blocks.append((stage, stage_lines(stage, config[stage]), UINT8))
    if "segmentation" not in config:
        raise ValueError("config has no segmentation section")
    blocks.append(("segmentation", stage_lines("segmentation", config["segmentation"]),
                   BOOL))
    if config.get("morphology"):
        blocks.append(("morphology", stage_lines("morphology", config["morphology"]), BOOL))
    measurement = dict(config.get("measurement") or {})
    measurement_lines = ["connected components (8-conn.)",
                         *stage_lines("measurement", measurement)]
    blocks.append(("measurement", measurement_lines, "boxes, count, area %"))
    if config.get("decision"):
        blocks.append(("decision", stage_lines("decision", config["decision"]),
                       "defective: bool"))
    return blocks


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_dot(config: dict) -> str:
    """Graphviz source for one pipeline, top to bottom, typed arrows."""
    name = str(config.get("name", "pipeline"))
    scaled = "reference_width" in config
    title = name.replace("_", " ").title()
    subtitle = (f"pixel parameters for {config['reference_width']}-px cells, "
                "scaled with image width" if scaled else "parameters in pixels")
    lines = [
        "digraph pipeline {",
        '  graph [rankdir=TB, nodesep=0.3, ranksep=0.35, fontname="Helvetica", '
        f'labelloc=t, label=<<b>{_escape(title)}</b><br/>'
        f'<font point-size="10">{_escape(subtitle)}<br/>'
        "filters compute in float64 inside a block and return uint8</font>>];",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
        'color="#555555", width=3.2];',
        '  edge [fontname="Helvetica", fontsize=10, color="#555555"];',
    ]
    blocks = pipeline_blocks(config)
    for index, (stage, body, _) in enumerate(blocks):
        heading = "Input" if stage == "input" else STAGE_TITLES[stage]
        rows = "".join(f'<br/><font point-size="10">{_escape(line)}</font>' for line in body)
        lines.append(f'  s{index} [label=<<b>{heading}</b>{rows}>, '
                     f'fillcolor="{STAGE_COLOURS[stage]}"];')
    lines.append('  out [shape=plaintext, style="", label="result"];')
    for index, (_, _, out_type) in enumerate(blocks):
        target = f"s{index + 1}" if index + 1 < len(blocks) else "out"
        lines.append(f'  s{index} -> {target} [label="  {_escape(out_type)}"];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def render(config_paths: Sequence[str | Path], out_dir: str | Path) -> list[Path]:
    """Write ``<name>.dot``, ``.svg`` and ``.png`` for each config; return the svg paths."""
    if shutil.which("dot") is None:
        raise RuntimeError("Graphviz 'dot' is not installed")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for path in config_paths:
        config = load_pipeline_config(path)
        stem = out / str(config.get("name", Path(path).stem))
        dot_path = stem.with_suffix(".dot")
        dot_path.write_text(to_dot(config), encoding="utf-8")
        for fmt, extra in (("svg", []), ("png", ["-Gdpi=200"])):
            subprocess.run(["dot", f"-T{fmt}", *extra, str(dot_path), "-o",
                            str(stem.with_suffix(f".{fmt}"))], check=True)
        written.append(stem.with_suffix(".svg"))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", default=list(DEFAULT_CONFIGS))
    parser.add_argument("--out", default="report/figures")
    args = parser.parse_args(argv)
    for path in render(args.configs, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
