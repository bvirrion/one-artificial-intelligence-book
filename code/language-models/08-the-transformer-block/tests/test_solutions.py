"""Every numerical answer in the solutions file, recomputed."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
FIRST = [3.63, 3.40, 3.17, 3.19, 3.17, 3.12, 3.13, 3.07, 3.03]
SECOND = [3.63, 3.41, 3.18, 3.21, 3.17, 3.12, 3.12, 3.07, 3.05]
PARAMS = [80384, 80384, 113472, 113472, 117568, 117824, 117952, 167680, 267136]


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True).stdout


def test_counts_and_memory():
    d = 64
    assert 12 * d * d + 9 * d == 49_728 and 8 * d * d + 5 * d == 33_088
    assert 512 * 64 + 32 * 64 + 2 * 49_728 + 128 + 64 * 512 == 167_168
    assert 32 * 2 * 32 * 32 * 4 == 262_144 and round(32 * 16 * 1024**2 * 4 / 1e9, 1) == 2.1


def test_transpose_rows_for_four_heads():
    leak = [t for t in range(32) if 4 * (t % 8) + 3 > t]
    assert len(leak) == 17 and leak[-1] == 23 and 31 not in leak


def test_problem_table():
    mean = [(a + b) / 2 for a, b in zip(FIRST, SECOND, strict=True)]
    steps = [round(mean[i] - mean[i - 1], 3) for i in range(1, 9)]
    assert steps == [-0.225, -0.23, 0.025, -0.03, -0.05, 0.005, -0.055, -0.03]
    assert [PARAMS[i] - PARAMS[i - 1] for i in range(1, 9)] == [0, 33088, 0, 4096, 256, 128, 49728, 99456]
    spread = [round(abs(a - b), 2) for a, b in zip(FIRST, SECOND, strict=True)]
    assert max(spread) == 0.02 and sorted(spread)[4] == 0.01
    assert round(0.23 / 33.088, 4) == 0.007 and round(0.03 / 4.096, 4) == 0.0073 and round(0.05 / 0.256, 2) == 0.2
    assert round(0.055 / 49.728, 4) == 0.0011 and round(0.03 / 99.456, 4) == 0.0003
    assert round(0.055 / 15, 4) == 0.0037 and round(0.03 / 36, 4) == 0.0008
    assert round(3.035 - 3.011, 3) == 0.024 and round(3000 * 32 * 32 / 237_130) == 13


@pytest.mark.reference
def test_exercise_scripts():
    out = script("equal_compute.py")
    assert "step  3000  train  3.01  val  3.11" in out and "step  1500  train  3.30  val  3.37" in out
    assert "step   750  train  3.58  val  3.51" in out
    out = script("ff_mult.py")
    for line in ("m = 1: 92672", "m = 2: 100928", "m = 8: 150464", "train  3.19  val  3.20", "train  2.93  val  3.07"):
        assert line in out
    out = script("heads.py")
    assert out.count("117440 parameters") == 4 and "train  2.99  val  3.09" in out
    out = script("warmup.py")
    assert "post-norm, warm-up   0: val 5.27" in out and "post-norm, warm-up 200: val 3.09" in out
    assert "pre-norm,  warm-up   0: val 4.15" in out and "pre-norm,  warm-up 200: val 3.26" in out
