"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True).stdout


def test_by_hand():
    assert 0.9 * 0.9 * 5 == pytest.approx(4.05)
    assert 0.9 + 0.1 / 4 == pytest.approx(0.925) and 0.925 * 5 == pytest.approx(4.625)
    assert 0.025 * 5 == pytest.approx(0.125) and 23 * 4 == 92
    assert round(1 - 0.9**10, 3) == 0.651 and round(1 - 0.99**100, 3) == 0.634 and round(1 - 1 / math.e, 3) == 0.632
    assert round(math.log(1.4) / math.log(1 / 0.9), 2) == 3.19 and round(math.log(1.4) / math.log(1 / 0.95), 2) == 6.56
    assert round(math.log(100) / math.log(1 / 0.99)) == 458


def test_step_cost():
    out = run("step_cost.py")
    assert "cost 0.1: crossing at gamma 0.9613" in out and "cost 0.5: crossing at gamma 0.9999" in out
    assert "[4.31, 2.779]" in out
    assert 5 * 0.9 - 0.1 * 1.9 == pytest.approx(4.31)
    assert round(7 * 0.9**7 - 0.1 * (1 - 0.9**8) / 0.1, 3) == 2.779


def test_random_policy():
    assert "solve 4.271, rollouts 4.274, difference 0.36" in run("random_policy.py")


def test_watershed():
    out = run("watershed.py")
    assert "gamma 0.9: squares where the far prize wins: 17 of 23" in out
    assert "gamma 0.95: squares where the far prize wins: 23 of 23" in out


def test_truncation_gap():
    out = run("truncation_gap.py")
    for row in ("4     0.004              6.466                    6.466",
                "8     3.903              2.567                    2.567",
                "12     6.361              0.108                    0.108"):
        assert row in out


def test_depot():
    out = run("depot.py")
    assert round(0.81 / 0.91, 4) == 0.8901
    assert "closed form near, far: 4.402 3.065" in out and "solver near, far:      [4.402, 3.065]" in out
    assert "crossing at slip 0.1 from the closed form: 0.9506" in out
    for row in ("0.9455  18.34  17.83", "0.9588  24.28  23.78", "0.9876  80.75  80.24", "0.9701  33.41  32.91",
                "0.7937   4.85   4.33", "0.1000   1.11   0.43", "0.0100   1.01   0.22"):
        assert row in out
    for row in (" 0.1   0.9506  20.26  18.24", " 0.2   0.9559  22.67  18.14", " 0.3   0.9612  25.77  18.04"):
        assert row in out
    assert round(6 / math.log(1.4), 2) == 17.83
    assert round(50 / math.log(3) + 0.5, 1) == 46.0 and round(1 - 1 / 46, 4) == 0.9783 and round(3 ** (-1 / 50), 4) == 0.9783
    assert [round((h - r) / h * 100) for h, r in ((18.34, 17.83), (4.85, 4.33), (1.11, 0.43), (1.01, 0.22))] == [3, 11, 61, 78]
