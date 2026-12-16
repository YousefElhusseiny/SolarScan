"""Image loading, annotation parsing, data splitting, and controlled noise."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from src.pipeline import Box


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as grayscale uint8 with values in the range [0, 255].

    Args:
        path: Path to an encoded image file.

    Returns:
        A grayscale uint8 array with shape (H, W) and values in [0, 255].

    Raises:
        FileNotFoundError: If the file cannot be read as an image.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image)
    return image


# Classes scored by every metric (decided 26 Nov, see docs/dataset_card.md): each has
# >= 50 training boxes and a visible dark signature in EL images. Boxes of any other
# class (corner, fragment, scratch, printing_error) are ignored during evaluation.
IN_SCOPE_CLASSES = frozenset({
    "crack",
    "finger",
    "black_core",
    "thick_line",
    "star_crack",
    "horizontal_dislocation",
    "vertical_dislocation",
    "short_circuit",
})


def load_annotations(xml_path: str | Path) -> list[tuple[str, Box]]:
    """Parse Pascal VOC objects into class names and zero-based inclusive boxes.

    Args:
        xml_path: Path to a Pascal VOC XML annotation.

    Returns:
        A list of (class_name, box) pairs. Boxes are (x_min, y_min, x_max, y_max),
        zero-based and inclusive. Images without objects return an empty list.

    Raises:
        ValueError: If an object's name or bounding box is malformed.
    """
    root = ET.parse(xml_path).getroot()
    annotations: list[tuple[str, Box]] = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        box_node = obj.find("bndbox")
        if (
            name_node is None
            or box_node is None
            or not name_node.text
            or not name_node.text.strip()
        ):
            raise ValueError(f"Malformed object annotation in {xml_path}")
        try:
            xmin = int(box_node.findtext("xmin", ""))
            ymin = int(box_node.findtext("ymin", ""))
            xmax = int(box_node.findtext("xmax", ""))
            ymax = int(box_node.findtext("ymax", ""))
        except ValueError as exc:
            raise ValueError(f"Malformed box coordinates in {xml_path}") from exc
        if xmax < xmin or ymax < ymin:
            raise ValueError(f"Invalid Pascal VOC box coordinates in {xml_path}")
        # VOC is 1-based, but converted datasets sometimes write 0; clamp to the image.
        box = (max(xmin - 1, 0), max(ymin - 1, 0), max(xmax - 1, 0), max(ymax - 1, 0))
        annotations.append((name_node.text.strip(), box))
    return annotations


def make_split(
    ids: list[str] | tuple[str, ...],
    dev_fraction: float = 0.7,
    seed: int = 0,
) -> tuple[list[str], list[str]]:
    """Shuffle unique image IDs deterministically into development and test sets.

    Args:
        ids: Unique image identifiers, typically strings.
        dev_fraction: Fraction assigned to development, strictly between 0 and 1.
        seed: Random seed used for the shuffle.

    Returns:
        Two shuffled lists, (dev_ids, test_ids), containing every input ID once.
    """
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError("dev_fraction must be strictly between 0 and 1")
    if len(set(ids)) != len(ids):
        raise ValueError("ids must be unique")

    shuffled = np.asarray(ids, dtype=object)[
        np.random.default_rng(seed).permutation(len(ids))
    ].tolist()
    dev_count = int(round(len(shuffled) * dev_fraction))
    if len(shuffled) >= 2:
        dev_count = min(max(dev_count, 1), len(shuffled) - 1)
    return shuffled[:dev_count], shuffled[dev_count:]


def save_split(
    dev_ids: Sequence[str],
    test_ids: Sequence[str],
    out_dir: str | Path,
) -> str:
    """Write immutable development and test manifests and return the test SHA-256.

    Args:
        dev_ids: Nonempty sequence of unique development image IDs.
        test_ids: Nonempty sequence of unique test image IDs, disjoint from ``dev_ids``.
        out_dir: Directory in which to create ``dev.txt`` and ``test.txt``.

    Returns:
        SHA-256 hex digest of the exact UTF-8 bytes written to ``test.txt``.

    Raises:
        ValueError: If either ID sequence is invalid or the sequences overlap.
        FileExistsError: If ``test.txt`` already exists, or ``dev.txt`` exists with
            different IDs. An existing, identical ``dev.txt`` is kept as it is.
    """
    named_ids = (("dev_ids", dev_ids), ("test_ids", test_ids))
    for name, ids in named_ids:
        if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
            raise ValueError(f"{name} must be a sequence of image IDs")
        if not ids:
            raise ValueError(f"{name} must not be empty")
        if any(
            not isinstance(image_id, str)
            or not image_id
            or image_id in {".", ".."}
            or image_id != image_id.strip()
            or "/" in image_id
            or "\\" in image_id
            or "\x00" in image_id
            or "\n" in image_id
            or "\r" in image_id
            for image_id in ids
        ):
            raise ValueError(f"{name} must contain nonempty, single-line IDs")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name} must contain unique IDs")

    if set(dev_ids) & set(test_ids):
        raise ValueError("dev_ids and test_ids must be disjoint")

    output_dir = Path(out_dir)
    dev_path = output_dir / "dev.txt"
    test_path = output_dir / "test.txt"
    dev_bytes = ("\n".join(sorted(dev_ids)) + "\n").encode("utf-8")
    test_bytes = ("\n".join(sorted(test_ids)) + "\n").encode("utf-8")
    if test_path.exists():
        raise FileExistsError("test.txt already exists; refusing to overwrite a locked split")
    # dev.txt is locked before the test sample; accept it only if it is byte-identical.
    if dev_path.exists() and dev_path.read_bytes() != dev_bytes:
        raise FileExistsError("dev.txt has different IDs; refusing to overwrite it")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not dev_path.exists():
        dev_path.write_bytes(dev_bytes)
    test_path.write_bytes(test_bytes)
    return hashlib.sha256(test_bytes).hexdigest()


def _validate_noise_input(image: np.ndarray, level: float) -> None:
    """Validate a grayscale uint8 image and a finite nonnegative noise level.

    Args:
        image: Expected uint8 array with shape (H, W) and range [0, 255].
        level: Finite nonnegative noise strength.

    Returns:
        None.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8 and values in [0, 255]")
    if not np.isfinite(level) or level < 0:
        raise ValueError("level must be finite and nonnegative")


def add_noise(
    image: np.ndarray,
    kind: str,
    level: float,
    seed: int,
) -> np.ndarray:
    """Add seeded Gaussian, salt-pepper, speckle, or Poisson noise.

    Args:
        image: Grayscale uint8 array with shape (H, W) and values in [0, 255].
        kind: One of ``gaussian``, ``salt_pepper``, ``speckle``, or ``poisson``.
        level: Gaussian standard deviation in intensity units; total salt/pepper
            probability; speckle standard deviation relative to intensity; or
            positive peak photon count for Poisson noise.
        seed: Random seed, fixed for reproducible output.

    Returns:
        A grayscale uint8 array with shape (H, W), clipped to [0, 255].
    """
    _validate_noise_input(image, level)
    supported = {"gaussian", "salt_pepper", "speckle", "poisson"}
    if kind not in supported:
        raise ValueError(f"kind must be one of {sorted(supported)}")
    if kind == "salt_pepper" and level > 1:
        raise ValueError("salt_pepper level must be a probability in [0, 1]")
    if kind == "poisson" and level == 0:
        raise ValueError("poisson level must be greater than zero")

    rng = np.random.default_rng(seed)
    source = image.astype(np.float64)
    if kind == "gaussian":
        result = source + rng.normal(0.0, level, image.shape)
    elif kind == "salt_pepper":
        result = source.copy()
        draws = rng.random(image.shape)
        result[draws < level / 2.0] = 0.0
        result[(draws >= level / 2.0) & (draws < level)] = 255.0
    elif kind == "speckle":
        result = source + source * rng.normal(0.0, level, image.shape)
    else:
        normalized = source / 255.0
        result = rng.poisson(normalized * level) * (255.0 / level)
    return np.rint(np.clip(result, 0.0, 255.0)).astype(np.uint8)


def downsample(image: np.ndarray, factor: int) -> np.ndarray:
    """Downsample a grayscale uint8 image using nearest-neighbour sampling.

    Args:
        image: Grayscale uint8 array with shape (H, W) and values in [0, 255].
        factor: Positive integer reduction factor.

    Returns:
        A grayscale uint8 array with shape
        (max(1, H // factor), max(1, W // factor)).
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8 and values in [0, 255]")
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)):
        raise ValueError("factor must be a positive integer")
    if factor < 1:
        raise ValueError("factor must be a positive integer")

    height, width = image.shape
    out_height = max(1, height // factor)
    out_width = max(1, width // factor)
    rows = (np.arange(out_height) * height // out_height).astype(int)
    cols = (np.arange(out_width) * width // out_width).astype(int)
    return image[np.ix_(rows, cols)]


def quantize_gray_levels(image: np.ndarray, levels: int) -> np.ndarray:
    """Reduce a grayscale uint8 image to ``levels`` evenly spaced gray levels.

    Uniform quantisation: with step ``s = 256 // levels`` every value ``v`` maps to the
    lower edge of its bin, ``(v // s) * s``. For 64 levels ``s = 4``, so 0-3 -> 0,
    4-7 -> 4, ..., 252-255 -> 252. ``levels = 256`` returns an unchanged copy.

    Args:
        image: Grayscale uint8 array with shape (H, W) and values in [0, 255].
        levels: Number of gray levels, a power of two in [2, 256].

    Returns:
        A grayscale uint8 array with the same shape and at most ``levels`` distinct
        values, each a multiple of ``256 // levels``.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8 and values in [0, 255]")
    if (
        isinstance(levels, bool)
        or not isinstance(levels, (int, np.integer))
        or not 2 <= levels <= 256
        or levels & (levels - 1)
    ):
        raise ValueError("levels must be a power of two in [2, 256]")
    step = 256 // int(levels)
    return (image // step) * step
