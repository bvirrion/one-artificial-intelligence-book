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


def test_exercises_1_to_3():
    bits = 37.2 / math.log(2)
    assert f"{bits:.1f}" == "53.7" and f"{bits / 49:.1f}" == "1.1" and round(6272 / bits) == 117
    assert round(241.9 / math.log(2)) == 349 and round(279.1 / math.log(2)) == 403
    assert round(-279.1 + 285.2, 1) == 6.1 and round(-279.1 + 285.6, 1) == 6.5


def test_exercises_6_to_8():
    assert round(455.14 - 239.41, 1) == 215.7 and round(455.14 - 89.34, 1) == 365.8
    assert round(100 * 215.73 / 365.8) == 59 and round(239.41 / 109.92, 1) == 2.2
    assert 196 + 196 * 197 // 2 == 19502 and 50 * 19502 < 1e6
    assert round(-280.4 + 287.2, 1) == 6.8 and round(-272.5 + 273.5, 1) == 1.0
    assert round(-280.4 + 307.4, 1) == 27.0 and round(-272.5 + 281.1, 1) == 8.6


def test_problem_arithmetic():
    pts = [(78.73, 220.12), (56.47, 228.73), (37.22, 241.89), (22.16, 263.47), (11.43, 293.70)]
    slopes = [round((b[1] - a[1]) / (b[0] - a[0]), 2) for a, b in zip(pts, pts[1:], strict=False)]
    assert slopes == [-0.39, -0.68, -1.43, -2.82]
    for s, (lo, hi) in zip(slopes, ((0.25, 0.5), (0.5, 1), (1, 2), (2, 4)), strict=True):
        assert lo < -s < hi
    pairs = ((520.12, 44.65), (475.96, 69.54), (455.14, 109.92), (505.52, 216.11), (604.28, 397.83))
    assert [round(a / b, 1) for a, b in pairs] == [11.6, 6.8, 4.1, 2.3, 1.5]
    assert round(113.6 - 53.7, 1) == 59.9 and round(113.6 / 53.7, 1) == 2.1
    assert round(0.60 - 0.529, 3) == 0.071 and round(44.65 / 20, 1) == 2.2 and round(23.33 / 20 - 1, 2) == 0.17
    assert round(109.92 / 44.65, 1) == 2.5
    assert [round(78.73 / math.log(2), 1), round(11.43 / math.log(2), 1)] == [113.6, 16.5]


@pytest.mark.reference
def test_exercise_scripts():
    text = run("inactive.py")
    assert "49 active latent numbers of 196" in text and "set to 0: 0.03298" in text
    assert "0.50       0.010         0.225" in run("interpolate.py")
    text = run("components.py")
    assert " 1 components   confident 0.171  Frechet 239.41" in text
    assert "50 components   confident 0.516  Frechet  89.34" in text


@pytest.mark.reference
def test_long_scripts():
    assert "0.25   78.7                          7.4                           71.3" in run("surgery.py")
    assert "4.00  -307.4                   -281.1   26.3" in run("iw_gap.py")
    text = run("operating_point.py")
    assert text.count("REJECT") == 10
    assert "confident  0.529 FAIL  frechet 44.651 FAIL  copy  0.967 pass" in text
