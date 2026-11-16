"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from s03_mask import MaskedConv2d  # noqa: E402
from s07_test import dependencies  # noqa: E402
from s08_blind_spot import unseen  # noqa: E402
from s09_gated import GatedPixelCNN  # noqa: E402


def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script), *args],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_mask_counts():
    for k, a, b in ((3, 4, 5), (5, 12, 13), (7, 24, 25)):
        assert MaskedConv2d(1, 1, k, "A").mask.sum() == a and MaskedConv2d(1, 1, k, "B").mask.sum() == b


def test_exercise_2_bits_per_digit():
    assert f"{64 * 2.433:.1f}" == "155.7" and f"{64 * 1.801:.1f}" == "115.3"
    assert f"{64 * 2.433 * math.log(2):.1f}" == "107.9" and f"{64 * 1.801 * math.log(2):.1f}" == "79.9"
    assert f"{64 * (2.433 - 1.801):.1f}" == "40.4"
    assert math.ceil(math.log2(17)) * 64 == 320 and f"{64 * math.log2(17):.1f}" == "261.6"
    assert round(100 * 115.3 / 320) == 36


def test_exercise_3_calls():
    assert 28 * 28 == 784 and 64 * 64 * 3 == 12288 and 64 * 64 == 4096


def test_exercise_6_direct_violations():
    assert 3 * 56 - 14 == 154


def test_exercise_8_standard_error():
    assert f"{math.sqrt(0.86 * 0.14 / 50):.3f}" == "0.049"


def test_problem_view_at_28():
    deps = dependencies(GatedPixelCNN(width=4, layers=6, levels=8), size=28, levels=8, trials=2)
    i = 27 * 28 + 27
    assert len(unseen(deps, i)) == 602 == 14 * 28 + 13 * 15 + 15
    deps = dependencies(GatedPixelCNN(width=4, layers=14, levels=8), size=28, levels=8, trials=2)
    assert len(unseen(deps, i)) == 0


def test_problem_wedge_formula_and_quarter():
    def wedge(r, c, w):
        return sum(max(0, w - 1 - c - d) for d in range(1, r + 1))
    assert wedge(4, 4, 8) == 3
    n = 400
    assert abs(wedge(n // 2, n // 2, n) / (n * n / 2) - 0.25) < 0.01


@pytest.mark.reference
def test_exercise_4_script():
    o = run("controls.py")
    for text in ("raster order, width 32: 47121 parameters, train 1.791, test 1.857",
                 "column order, width 32: 47121 parameters, train 1.786, test 1.859",
                 "raster order, width 48: 105233 parameters, train 1.732, test 1.847"):
        assert text in o


def test_exercise_5_script():
    o = run("blind.py")
    rows = [line.split() for line in o.splitlines()[1:]]
    assert [int(r[1]) for r in rows] == [32, 25, 15, 3, 3, 3, 3, 3]
    assert [int(r[2]) for r in rows] == [29, 19, 5, 0, 0, 0, 0, 0]


@pytest.mark.reference
def test_exercise_6_script():
    o = run("leak_below.py")
    assert "violations: 441" in o and "mutant: train 0.227, test 0.228" in o


@pytest.mark.reference
def test_exercise_7_script():
    o = run("exposure.py")
    assert "true top: true bottom half 1.699 bits per pixel; completions judged right 0.793" in o
    assert "jittered top: true bottom half 1.744 bits per pixel; completions judged right 0.688" in o


@pytest.mark.reference
def test_exercise_8_script():
    o = run("per_class.py")
    assert "    1                  0.86                     9 (5)                      0.95" in o
    assert "    9                  0.94                     1 (1)                      0.91" in o
    assert "all: 0.942" in o


def test_problem_fits_from_the_printed_times():
    ms = (0.79, 1.72, 4.43)
    a = math.log(ms[2] / ms[0]) / math.log(16)
    assert f"{a:.2f}" == "0.62" and f"{4.43 * 4 ** a:.1f}" == "10.5"
    assert round(3136 * 4.43 * 4 ** a / 1000) == 33
    assert round(4.43 * (196608 / 784) ** a) == 138 and f"{196608 * 4.43e-3 / 60:.1f}" == "14.5"
    assert f"{math.log(569.4 / 52.0) / math.log(16):.2f}" == "0.86"
    assert [f"{100 * b / (3 * n):.1f}" for b, n in ((52.0, 49), (174.3, 196), (569.4, 784))] == \
        ["35.4", "29.6", "24.2"]
    assert round(3.48 / (3 * 4.43e-3), -1) == 260


@pytest.mark.reference
def test_problem_script():
    o = run("price.py")
    for text in ("    7        2.121             1.061        52.0", "   14        2.034             0.889       174.3",
                 "   28        1.914             0.726       569.4"):
        assert text in o
