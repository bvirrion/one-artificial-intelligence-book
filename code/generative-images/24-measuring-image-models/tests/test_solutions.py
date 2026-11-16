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


def test_exercise_1_closed_forms():
    m, s, d = 0.5, 1.5, 8
    assert m**2 + (1 - s) ** 2 == 0.5 and d * m**2 + d * (1 - s) ** 2 == 4.0


def test_exercise_2_bias_size():
    d = 128
    assert d + d * (d + 1) / 4 == 4256
    assert round((2048 + 2048 * 2049 / 4) / 4256) == 247  # about 250 times larger


def test_exercise_3_bounds():
    assert math.exp(math.log(10)) == pytest.approx(10)


def test_trials_for_80_percent_power():
    p = 0.446
    assert round((1.96 + 0.84) ** 2 * p * (1 - p) / (p - 0.5) ** 2, -1) == 660
    assert round(1 - p, 3) == 0.554


def test_problem_and_ex4_arithmetic():
    assert round(16.92 * 250, -2) == 4200 and round(9.36 * 500, -2) == 4700
    assert round(5.58 * 1000, -2) == 5600 and round(2.88 * 2000, -2) == 5800
    assert round(44.2 - 1.5) == 43 and round(41.1 - 1.5) == 40


@pytest.mark.reference
def test_exercise_4_real_floor():
    out = run("real_floor.py")
    for line in ("   250 real images: FID 16.92 +- 3.84", "   500 real images: FID  9.36 +- 1.75",
                 "10,000 real images: FID  0.59 +- 0.00"):
        assert line in out


@pytest.mark.reference
def test_exercise_5_seeds_needed():
    out = run("seeds_needed.py")
    assert "20 draws of 500: A - B = 4.00 +- 6.49; A worse in 15 of 20" in out
    assert "first  5 draws: paired t-test p = 0.806" in out
    assert "first 20 draws: paired t-test p = 0.013" in out


@pytest.mark.reference
def test_exercise_6_pr_k():
    out = run("pr_k.py")
    assert "model B, k = 10: precision 0.992, recall 0.749" in out
    assert "VAE, k =  5: precision 0.501, recall 0.356" in out


@pytest.mark.reference
def test_exercise_7_copy_fraction():
    out = run("copy_fraction.py")
    assert "copies  10%: FID  32.2; of 500 checked,  37 copies,  37 flagged" in out
    assert "copies  50%: FID  10.3; of 500 checked, 223 copies, 223 flagged" in out
