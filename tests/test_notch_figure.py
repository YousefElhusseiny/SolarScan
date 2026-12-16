import cv2
import numpy as np

from src import notch_figure as nf


def _stripes(size=64, k=8):
    x = np.arange(size)
    row = 128 + 50 * np.sin(2 * np.pi * k * x / size)
    return np.tile(np.rint(row), (size, 1)).astype(np.uint8)


def test_notch_report_removes_stripes():
    img = _stripes()
    rep = nf.notch_report(img, n_peaks=1, d0=3, exclude=3)
    assert rep["peaks"] == [(32, 24)]
    assert rep["out"].dtype == np.uint8 and rep["out"].std() < 0.2 * img.std()
    assert rep["mean_abs_diff"] > 10
    assert rep["energy_removed_pct"] > 90
    assert np.allclose(rep["diff"], img.astype(float) - rep["out"].astype(float))


def test_describe_peaks_period():
    # 8 cycles across 64 pixels -> period 8 px
    line = nf.describe_peaks((64, 64), [(32, 24)])[0]
    assert "offset (+0, -8)" in line and "period 8.0 px" in line


def test_main_writes_png(tmp_path, capsys):
    path = tmp_path / "cell.png"
    cv2.imwrite(str(path), _stripes())
    out = tmp_path / "fig.png"
    nf.main(["--image", str(path), "--out", str(out), "--n-peaks", "1",
             "--exclude", "3", "--dpi", "50"])
    assert out.is_file() and out.stat().st_size > 1000
    assert "energy removed" in capsys.readouterr().out
