"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_arithmetic():
    rates = {0.0: 4149.6, 0.001: 813.2, 0.01: 322.4}
    nats = [round(r / 196, 2) for r in rates.values()]
    bits = [round(r / 196 / math.log(2), 2) for r in rates.values()]
    assert nats == [21.17, 4.15, 1.64] and bits == [30.54, 5.99, 2.37]
    assert round(4149.6 / 322.4) == 13 and round(4149.6 - 322.4, -2) == 3800
    scaled = [round(sd * 0.5738, 3) for sd in (2.569, 1.130, 0.804, 1.377)]
    assert scaled == [1.474, 0.648, 0.461, 0.790]
    assert [round(2 * math.log(v), 2) for v in scaled] == [0.78, -0.87, -1.55, -0.47]
    assert round((6.264 / 1.758) ** 2) == 13
    assert [round(sd / 4.389, 2) for sd in (6.264, 1.758)] == [1.43, 0.40]
    assert round(158.793 - 142.017, 1) == 16.8 and round(10.871 - 8.465, 1) == 2.4
    assert round(51.739 - 39.393, 1) == 12.3
    assert round(1.743 ** 2, 2) == 3.04 and round(2 * math.log(1.743), 2) == 1.11


@pytest.mark.reference
def test_shift():
    text = run("shift.py")
    for line in ("variance 19.253, log SNR shift +2.958; signal > noise until step 53 (scaled: 26)",
                 "variance  3.044, log SNR shift +1.113; signal > noise until step 36",
                 "variance  0.938, log SNR shift -0.064; signal > noise until step 25",
                 "0.0456 nats raw, 0.0024 scaled", "0.0066 nats raw, 0.0022 scaled"):
        assert line in text


@pytest.mark.reference
def test_rebuild_pixel():
    text = run("rebuild_pixel.py")
    assert "Frechet 158.793, class gap 0.240" in text and "Frechet 142.017, class gap 0.146" in text


@pytest.mark.reference
def test_scale_check():
    text = run("scale_check.py")
    for line in ("beta   0.0 scaled: log variance +0.000 overall, worst channel -1.819: FAIL",
                 "beta 0.001 scaled: log variance +0.000 overall, worst channel -1.547: FAIL",
                 "beta  0.01 raw   : log variance -0.064 overall, worst channel -1.332: FAIL",
                 "beta  0.01 scaled: log variance +0.000 overall, worst channel -1.268: FAIL"):
        assert line in text
    assert "pass" not in text


@pytest.mark.reference
def test_interpolate():
    text = run("interpolate.py")
    for line in ("pixels             : reader sure of 0.453 of the in-between images; at the midpoint 0.355",
                 "beta 0.001: reader sure of 0.492 of the in-between images; at the midpoint 0.180",
                 "beta 1.0  : reader sure of 0.296 of the in-between images; at the midpoint 0.100"):
        assert line in text


@pytest.mark.reference
def test_floor_by_factor():
    text = run("floor_by_factor.py")
    for f in ("Frechet 5.740", "Frechet 105.051", "Frechet 445.134", "Frechet 772.189",
              "Frechet 1189.034"):
        assert f in text
