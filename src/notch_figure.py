"""Report figure for the busbar notch filter (Member 4).

Shows one cell before and after ``frequency.busbar_notch``: the images and
their difference on the top row, the centred log spectrum with the detected
peaks, the spectrum after the notch and the notch transfer function below.

    python -m src.notch_figure --image <cell.jpg> --out experiments/figures/busbar_notch.png

Use one dev image only (never a test-split image).
"""
import argparse

import matplotlib
import numpy as np

from src import frequency
from src.data import load_image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.patches import Circle  # noqa: E402


def notch_report(img, n_peaks=4, d0=3, exclude=10):
    """Apply the busbar notch to img and return everything the figure needs.

    img: uint8 (H, W) 0-255. Returns a dict with: peaks (list of (row, col)
    in the centred spectrum), h (float64 notch transfer function), out (uint8
    notched image), diff (float64 img - out), mean_abs_diff, changed_pct
    (percent of pixels that change by more than 5 gray levels) and
    energy_removed_pct (percent of non-DC spectral energy inside the notches).
    """
    peaks = frequency.find_spectrum_peaks(img, n_peaks, exclude)
    h = frequency.notch_filter(img.shape, peaks, d0)
    out = frequency.apply_frequency_filter(img, h)
    diff = img.astype(np.float64) - out.astype(np.float64)
    spec = np.abs(frequency.dft_centered(img)) ** 2
    spec[img.shape[0] // 2, img.shape[1] // 2] = 0.0
    removed = 100.0 * spec[h == 0].sum() / spec.sum()
    return {
        "peaks": peaks, "h": h, "out": out, "diff": diff,
        "mean_abs_diff": float(np.abs(diff).mean()),
        "changed_pct": float(100.0 * (np.abs(diff) > 5).mean()),
        "energy_removed_pct": float(removed),
    }


def describe_peaks(shape, peaks):
    """Return one text line per peak: offset from the centre and stripe period."""
    m, n = shape
    lines = []
    for r, c in peaks:
        dr, dc = r - m // 2, c - n // 2
        cycles = float(np.hypot(dr / m, dc / n))
        period = 1.0 / cycles if cycles else float("inf")
        lines.append(f"peak at (row {r}, col {c}): offset ({dr:+d}, {dc:+d}), "
                     f"period {period:.1f} px")
    return lines


def make_figure(img, rep, d0, title=""):
    """Return a matplotlib Figure with the six panels (see module docstring)."""
    m, n = img.shape
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.6), constrained_layout=True)
    ax[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("(a) original")
    ax[0, 1].imshow(rep["out"], cmap="gray", vmin=0, vmax=255)
    ax[0, 1].set_title("(b) after busbar notch")
    lim = max(float(np.percentile(np.abs(rep["diff"]), 99.5)), 1.0)
    im = ax[0, 2].imshow(rep["diff"], cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[0, 2].set_title("(c) difference (a) - (b)")
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046, label="gray levels")
    s0 = frequency.log_spectrum(img)
    s1 = frequency.log_spectrum(rep["out"])
    vmax = float(s0.max())
    ax[1, 0].imshow(s0, cmap="magma", vmin=0, vmax=vmax)
    ax[1, 0].set_title("(d) log spectrum, detected peaks")
    for r, c in rep["peaks"]:
        for rr, cc in ((r, c), (2 * (m // 2) - r, 2 * (n // 2) - c)):
            ax[1, 0].add_patch(Circle((cc, rr), max(d0, 6), fill=False,
                                      edgecolor="cyan", linewidth=1.2))
    ax[1, 1].imshow(s1, cmap="magma", vmin=0, vmax=vmax)
    ax[1, 1].set_title("(e) log spectrum after notch")
    ax[1, 2].imshow(rep["h"], cmap="gray", vmin=0, vmax=1)
    ax[1, 2].set_title("(f) notch transfer function H")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    if title:
        fig.suptitle(title)
    return fig


def main(argv=None):
    """Load one dev image, build the figure, save it and print the numbers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="one dev cell image")
    parser.add_argument("--out", required=True, help="output PNG path")
    parser.add_argument("--n-peaks", type=int, default=4)
    parser.add_argument("--d0", type=float, default=3)
    parser.add_argument("--exclude", type=float, default=10)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)
    img = load_image(args.image)
    rep = notch_report(img, args.n_peaks, args.d0, args.exclude)
    fig = make_figure(img, rep, args.d0,
                      f"Busbar notch: {args.n_peaks} peaks, d0 = {args.d0:g}")
    fig.savefig(args.out, dpi=args.dpi)
    plt.close(fig)
    print("\n".join(describe_peaks(img.shape, rep["peaks"])))
    print(f"mean |difference|: {rep['mean_abs_diff']:.3f} gray levels")
    print(f"pixels changed by > 5 levels: {rep['changed_pct']:.2f} %")
    print(f"non-DC spectral energy removed: {rep['energy_removed_pct']:.2f} %")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
