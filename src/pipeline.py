"""Baselines and Pipelines A, B, C.

Owner: Tech Lead (role 1). Each pipeline is driven by one YAML file in ``configs/``.

Data flow between stages (block diagrams per pipeline: ``python -m src.block_diagrams``,
written to ``report/figures/``):

    raw image  --load_image-->  uint8 (H, W) 0-255
      --> enhancement / restoration / frequency --> uint8 (H, W)
          (filters compute in float64 internally and round back to uint8)
      --> segmentation              --> bool (H, W), True = defect candidate
      --> morphology                --> bool (H, W)
      --> measurement               --> list of boxes, count, area %
"""

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from src import enhancement, frequency, morphology, restoration, segmentation
from src.baselines import global_threshold

Box = tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max), inclusive pixel coords


@dataclass
class PipelineResult:
    """Output of every pipeline: the final mask, boxes and measurements."""

    mask: np.ndarray
    boxes: list[Box] = field(default_factory=list)
    area_pct: float = 0.0
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)

    @property
    def count(self) -> int:
        """Number of detected defect regions."""
        return len(self.boxes)

    @property
    def decision(self) -> str:
        """``"defective"`` if any region was found, else ``"ok"``."""
        return "defective" if self.boxes else "ok"


def boxes_to_mask(boxes: list[Box], shape: tuple[int, int]) -> np.ndarray:
    """Rasterise boxes into one binary mask (pure NumPy).

    Args:
        boxes: Inclusive boxes (x_min, y_min, x_max, y_max) in pixel coordinates.
            Parts outside the image are clipped.
        shape: Output mask shape (H, W).

    Returns:
        ``bool`` (H, W) mask, True inside any box. All False for an empty list.
    """
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    for x_min, y_min, x_max, y_max in boxes:
        x0, y0 = max(int(x_min), 0), max(int(y_min), 0)
        x1, y1 = min(int(x_max), width - 1), min(int(y_max), height - 1)
        if x0 <= x1 and y0 <= y1:
            mask[y0:y1 + 1, x0:x1 + 1] = True
    return mask


def _row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) column pairs, inclusive, of the True runs in one mask row."""
    padded = np.concatenate(([False], row, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[0::2].tolist(), (edges[1::2] - 1).tolist()))


def connected_components(mask: np.ndarray) -> tuple[int, np.ndarray]:
    """Label 8-connected foreground regions of a binary mask (pure NumPy + Python).

    Works on runs of True pixels rather than single pixels, which keeps the Python loop
    short on large images. Pass 1 finds the runs of every row and joins (union-find) each
    run with the runs of the row above that touch it, including diagonally: two runs
    touch when ``start <= prev_end + 1`` and ``end >= prev_start - 1``. Pass 2 gives every
    union-find root a final label 1..n and paints the runs.

    Args:
        mask: ``bool`` (H, W) mask, True = foreground.

    Returns:
        ``(n, labels)``: n regions, and an ``int32`` (H, W) label image with 0 for
        background and 1..n for the regions, numbered in raster order of their first
        pixel. Same partition as ``cv2.connectedComponents(mask, connectivity=8)``.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    mask = mask.astype(bool)
    height, width = mask.shape

    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs: list[tuple[int, int, int]] = []          # (row, start, end)
    prev: list[tuple[int, int, int]] = []          # (start, end, run index) of row above
    for r in range(height):
        current = []
        j = 0
        for start, end in _row_runs(mask[r]):
            idx = len(runs)
            runs.append((r, start, end))
            parent.append(idx)
            while j < len(prev) and prev[j][1] < start - 1:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] <= end + 1:
                union(idx, prev[k][2])
                k += 1
            current.append((start, end, idx))
        prev = current

    labels = np.zeros((height, width), dtype=np.int32)
    final: dict[int, int] = {}
    for idx, (r, start, end) in enumerate(runs):
        root = find(idx)
        if root not in final:
            final[root] = len(final) + 1
        labels[r, start:end + 1] = final[root]
    return len(final), labels


def measure_regions(
    mask: np.ndarray, min_area: int = 0, max_aspect: float | None = None
) -> tuple[list[Box], np.ndarray]:
    """Turn a candidate mask into defect boxes.

    Labels 8-connected regions, then drops regions smaller than ``min_area`` pixels and,
    if ``max_aspect`` is given, regions whose box is longer than ``max_aspect`` times its
    width (long thin grid lines and busbars).

    Args:
        mask: ``bool`` (H, W) candidate mask.
        min_area: Minimum region size in pixels.
        max_aspect: Maximum box aspect ratio (long side / short side), or None.

    Returns:
        ``(boxes, kept_mask)``: inclusive boxes of the kept regions in raster order, and a
        ``bool`` (H, W) mask containing only the kept regions.
    """
    n, labels = connected_components(mask)
    kept = np.zeros(mask.shape, dtype=bool)
    if n == 0:
        return [], kept
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]
    area = np.bincount(lab, minlength=n + 1)
    x0 = np.full(n + 1, mask.shape[1])
    y0 = np.full(n + 1, mask.shape[0])
    x1 = np.full(n + 1, -1)
    y1 = np.full(n + 1, -1)
    np.minimum.at(x0, lab, xs)
    np.minimum.at(y0, lab, ys)
    np.maximum.at(x1, lab, xs)
    np.maximum.at(y1, lab, ys)

    boxes: list[Box] = []
    keep = np.zeros(n + 1, dtype=bool)
    for i in range(1, n + 1):
        if area[i] < min_area:
            continue
        w, h = x1[i] - x0[i] + 1, y1[i] - y0[i] + 1
        if max_aspect is not None and max(w, h) / min(w, h) > max_aspect:
            continue
        keep[i] = True
        boxes.append((int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i])))
    kept = keep[labels]
    return boxes, kept


def _segment(image: np.ndarray, cfg: dict) -> np.ndarray:
    """Run the configured segmentation method and return a ``bool`` candidate mask.

    Methods: ``global`` (``threshold``), ``otsu``, ``adaptive`` (``block_size``, ``c``),
    edge-based ``sobel`` / ``prewitt`` / ``roberts`` / ``lines`` (optional ``threshold``,
    otherwise Otsu on the rescaled strength) and ``log`` (``sigma``; the positive LoG
    response, which peaks on thin dark lines). With ``exclude_busbars: true`` the
    busbar mask from ``segmentation.busbar_mask`` is removed from the result.
    """
    method = cfg.get("method")
    dark = cfg.get("dark_objects", True)
    threshold = cfg.get("threshold")
    edge_maps = {
        "sobel": segmentation.sobel_magnitude,
        "prewitt": segmentation.prewitt_magnitude,
        "roberts": segmentation.roberts_magnitude,
        "lines": segmentation.line_response,
    }
    if method == "global":
        mask = global_threshold(image, int(cfg.get("threshold", 127)))
        mask = mask if dark else ~mask
    elif method == "otsu":
        mask = segmentation.threshold_mask(image, segmentation.otsu_threshold(image), dark)
    elif method == "adaptive":
        mask = segmentation.adaptive_threshold(
            image, int(cfg["block_size"]), int(cfg["c"]), dark
        )
    elif method in edge_maps:
        mask = segmentation.edge_mask(edge_maps[method](image), threshold)
    elif method == "log":
        sigma = float(cfg.get("sigma", 2.0))
        response = np.clip(segmentation.log_filter(image, sigma), 0, None)
        mask = segmentation.edge_mask(response, threshold)
    else:
        raise ValueError(f"unsupported segmentation method: {method!r}")
    if cfg.get("exclude_busbars"):
        mask = mask & ~segmentation.busbar_mask(image)
    return mask


def _op(params: dict, key: str, default=None):
    """Read one operation parameter, with a clear error when a required one is missing."""
    if key in params:
        return params[key]
    if default is None:
        raise ValueError(f"operation {params.get('op')!r} needs '{key}'")
    return default


ENHANCEMENT_OPS = {
    "contrast_stretch": lambda img, p: enhancement.contrast_stretch(
        img, float(_op(p, "low_pct", 1.0)), float(_op(p, "high_pct", 99.0))),
    "gamma": lambda img, p: enhancement.gamma_correction(img, float(_op(p, "gamma"))),
    "histogram_equalization": lambda img, p: enhancement.histogram_equalization(img),
    "clahe": lambda img, p: enhancement.clahe(
        img, float(_op(p, "clip", 2.0)), (int(_op(p, "tiles", 8)),) * 2),
    "mean": lambda img, p: enhancement.mean_filter(img, int(_op(p, "ksize"))),
    "gaussian": lambda img, p: enhancement.gaussian_filter(
        img, int(_op(p, "ksize")), float(_op(p, "sigma", 1.0))),
    "median": lambda img, p: enhancement.median_smooth(img, int(_op(p, "ksize"))),
    "flatten_background": lambda img, p: enhancement.flatten_background(
        img, int(_op(p, "ksize"))),
}

RESTORATION_OPS = {
    "median": lambda img, p: restoration.median_filter(img, int(_op(p, "size", 3))),
    "arithmetic_mean": lambda img, p: restoration.arithmetic_mean(img, int(_op(p, "size", 3))),
    "geometric_mean": lambda img, p: restoration.geometric_mean(img, int(_op(p, "size", 3))),
    "harmonic_mean": lambda img, p: restoration.harmonic_mean(img, int(_op(p, "size", 3))),
    "contraharmonic": lambda img, p: restoration.contraharmonic_mean(
        img, int(_op(p, "size", 3)), float(_op(p, "q", 1.5))),
    "alpha_trimmed": lambda img, p: restoration.alpha_trimmed_mean(
        img, int(_op(p, "size", 3)), int(_op(p, "d", 2))),
    "max": lambda img, p: restoration.max_filter(img, int(_op(p, "size", 3))),
    "min": lambda img, p: restoration.min_filter(img, int(_op(p, "size", 3))),
    "midpoint": lambda img, p: restoration.midpoint_filter(img, int(_op(p, "size", 3))),
}

_LOWPASS = {
    "ideal": lambda shape, p: frequency.ideal_lowpass(shape, float(_op(p, "d0"))),
    "butterworth": lambda shape, p: frequency.butterworth_lowpass(
        shape, float(_op(p, "d0")), int(_op(p, "n", 2))),
    "gaussian": lambda shape, p: frequency.gaussian_lowpass(shape, float(_op(p, "d0"))),
}


def _frequency_op(img: np.ndarray, p: dict) -> np.ndarray:
    """``notch`` (target ``busbars``) or ``lowpass`` (``kind`` ideal/butterworth/gaussian)."""
    if p.get("op") == "notch":
        if p.get("target", "busbars") != "busbars":
            raise ValueError("notch supports target: busbars only")
        return frequency.busbar_notch(
            img, int(_op(p, "n_peaks", 4)), float(_op(p, "d0", 3)),
            float(_op(p, "exclude", 10)))
    if p.get("op") == "lowpass":
        kind = _op(p, "kind", "butterworth")
        if kind not in _LOWPASS:
            raise ValueError(f"unknown lowpass kind {kind!r}")
        return frequency.apply_frequency_filter(img, _LOWPASS[kind](img.shape, p))
    raise ValueError(f"unknown frequency operation {p.get('op')!r}")


FREQUENCY_OPS = {"notch": _frequency_op, "lowpass": _frequency_op}


def _apply_image_ops(image: np.ndarray, ops: list, table: dict, stage: str) -> np.ndarray:
    """Apply a list of ``{op: name, ...params}`` image operations in order (uint8 -> uint8)."""
    for p in ops:
        name = p.get("op") if isinstance(p, dict) else None
        if name not in table:
            raise ValueError(f"unknown {stage} operation {name!r}; known: {sorted(table)}")
        image = table[name](image, p)
        if image.dtype != np.uint8:
            raise TypeError(f"{stage} operation {name!r} must return uint8")
    return image


# Parameters measured in pixels. With ``reference_width`` in a config they scale with the
# image: a 512-px cell gets half the window size and a quarter of the minimum area of a
# 1024-px cell, so both sizes in the dataset are treated alike.
_ODD_LENGTH_KEYS = ("ksize", "size", "block_size")
_LENGTH_KEYS = ("d0", "exclude", "sigma")


def _odd(value: float, minimum: int) -> int:
    """Nearest odd integer to ``value``, at least ``minimum``."""
    n = int(round(value))
    if n % 2 == 0:
        n += 1 if value >= n else -1
    return max(n, minimum)


def scale_config(config: dict, width: int) -> dict:
    """Return a copy of ``config`` with pixel parameters scaled to an image ``width``.

    Only configs that set ``reference_width`` are scaled (the baselines are not). Window
    sizes (``ksize``, ``size``, ``block_size``) stay odd and keep their minimum of 3 if
    they started at 3 or more; ``d0``, ``exclude`` and ``sigma`` scale linearly;
    ``min_area`` scales with the square of the factor.
    """
    out = copy.deepcopy(config)
    ref = config.get("reference_width")
    if not ref:
        return out
    f = width / float(ref)

    def fix(params: dict) -> None:
        for k in _ODD_LENGTH_KEYS:
            if k in params:
                v = params[k]
                params[k] = _odd(v * f, 3 if v >= 3 else 1)
        for k in _LENGTH_KEYS:
            if k in params:
                params[k] = params[k] * f

    for stage in ("enhancement", "restoration", "frequency", "morphology"):
        for params in out.get(stage) or []:
            fix(params)
    if out.get("segmentation"):
        fix(out["segmentation"])
    meas = out.get("measurement") or {}
    if "min_area" in meas:
        meas["min_area"] = int(round(meas["min_area"] * f * f))
    return out


BASELINE_TRIVIAL = {
    "name": "baseline_trivial",
    "segmentation": {"method": "global", "threshold": 127, "dark_objects": True},
    "measurement": {"min_area": 0},
}

BASELINE_SIMPLE = {
    "name": "baseline_simple",
    "segmentation": {"method": "otsu", "dark_objects": True},
    "morphology": [{"op": "opening", "shape": "square", "size": 3}],
    "measurement": {"min_area": 0},
}


def baseline_trivial(image: np.ndarray) -> PipelineResult:
    """Baseline 1: fixed global threshold of 127 on the raw grayscale image."""
    return run(image, BASELINE_TRIVIAL)


def baseline_simple(image: np.ndarray) -> PipelineResult:
    """Baseline 2: Otsu threshold followed by one 3x3 square opening."""
    return run(image, BASELINE_SIMPLE)


def run(image: np.ndarray, config: dict) -> PipelineResult:
    """Run the pipeline described by ``config`` (a parsed ``configs/*.yaml`` file).

    Stages, in this fixed order, each optional except segmentation:

        enhancement  (list of ops, ``ENHANCEMENT_OPS``)   uint8 -> uint8
        restoration  (list of ops, ``RESTORATION_OPS``)   uint8 -> uint8
        frequency    (list of ops: notch / lowpass)       uint8 -> uint8
        segmentation (one method, see ``_segment``)       uint8 -> bool
        morphology   (list of ops, ``morphology.apply_operations``)  bool -> bool
        measurement  (``min_area``, ``max_aspect``)        bool -> boxes

    If the config sets ``reference_width``, pixel parameters are first scaled to this
    image's width (``scale_config``).

    Args:
        image: ``uint8`` (H, W) grayscale image, 0-255.
        config: Parsed pipeline configuration.

    Returns:
        ``PipelineResult`` with the final ``bool`` mask (kept regions only), boxes,
        defect area as % of the image, every intermediate image or mask in ``stages``
        and the time of each stage in seconds in ``timings_s``.
    """
    if "segmentation" not in config:
        raise ValueError("config needs a 'segmentation' section")
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("image must be uint8 (H, W)")
    config = scale_config(config, image.shape[1])

    stages: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    current = image
    for stage, table in (
        ("enhancement", ENHANCEMENT_OPS),
        ("restoration", RESTORATION_OPS),
        ("frequency", FREQUENCY_OPS),
    ):
        if config.get(stage):
            t = time.perf_counter()
            current = _apply_image_ops(current, config[stage], table, stage)
            timings[stage] = time.perf_counter() - t
            stages[stage] = current

    t = time.perf_counter()
    mask = _segment(current, config["segmentation"])
    timings["segmentation"] = time.perf_counter() - t
    stages["segmentation"] = mask

    if config.get("morphology"):
        t = time.perf_counter()
        mask = morphology.apply_operations(mask, config["morphology"])
        timings["morphology"] = time.perf_counter() - t
        stages["morphology"] = mask

    measurement = config.get("measurement") or {}
    t = time.perf_counter()
    boxes, kept = measure_regions(
        mask, int(measurement.get("min_area", 0)), measurement.get("max_aspect")
    )
    timings["measurement"] = time.perf_counter() - t

    return PipelineResult(
        mask=kept,
        boxes=boxes,
        area_pct=100.0 * float(kept.mean()),
        stages=stages,
        timings_s=timings,
    )
