"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/01-numpy-for-deep-learning.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def test_exercise_1():
    n = 256 * 3 * 224 * 224
    assert n == 38_535_168 and n / 2**20 == 36.75 and 4 * n / 2**20 == 147 and 8 * n / 2**20 == 294
    assert 3 * 224 * 224 == 150_528 and round(150_528 * 10**6 / 1e9, 1) == 150.5


def test_exercise_2():
    x = np.arange(12.0).reshape(3, 4)
    views = [x[1:, ::2], x.reshape(-1), x[1]]
    copies = [x[[1, 2]], x[x > 5], x.T.reshape(-1)]
    assert all(np.shares_memory(x, v) for v in views) and not any(np.shares_memory(x, c) for c in copies)


def test_exercise_3():
    a = np.zeros((4, 5, 6), dtype=np.float32)
    assert a.strides == (120, 24, 4) and 2 * 120 + 3 * 24 + 4 * 4 == 328
    t = a.transpose(2, 0, 1)
    assert t.shape == (6, 4, 5) and t.strides == (4, 120, 24) and 4 * 4 + 2 * 120 + 3 * 24 == 328


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True).stdout


def test_exercise_4_reference_run():
    out = run("keepdims.py")
    assert "operands could not be broadcast together with shapes (256,10) (256,)" in out and "[2.033 1.97  1.556]" in out
    assert "0.615" in out
    assert "2.033, 1.97, 1.556" in SOL and "up to 0.615" in SOL


def test_exercise_5_reference_run():
    out = run("near_duplicates.py")
    assert "NaNs 756 of which off the diagonal 378" in out and "after the clip: NaNs 0" in out
    assert "2.92" in out
    assert round(math.sqrt(8.5e-14) * 1e7, 1) == 2.9


@pytest.mark.reference
def test_exercise_6_reference_run():
    ratios = [float(x) for x in re.findall(r"ratio (\d+)", run("summation_error.py"))]
    assert ratios == [120, 309, 57, 150, 11, 119]
    assert round(1e6 / math.log2(1e6), -4) == 50_000
    assert round(1000 / math.sqrt(math.log2(1e6)), -1) == 220


@pytest.mark.reference
def test_exercise_7_shape_of_the_argument():
    out = run("pairs_stages.py")
    blocks = float(re.search(r"blocks of 50 rows: ([\d.]+) s", out).group(1))
    product = float(re.search(r"x @ y.T with y a copy of x: ([\d.]+) s", out).group(1))
    whole = sum(float(x) for x in re.findall(r"(?:difference|square|sum) ([\d.]+) s", out)[:3])
    assert whole > 1.5 * blocks and blocks > 3 * product


def test_exercise_8_reference_run():
    out = run("trains_to_mean.py")
    for m in re.finditer(r"w ([\d.-]+)  b ([\d.-]+)  mean of y ([\d.-]+)  loss ([\d.-]+)  var y ([\d.-]+)", out):
        assert float(m[1]) == 0.0 and m[2] == m[3] and m[4] == m[5]
    assert out.count("seed") == 3


def test_problem():
    assert 100_000**2 == 10**10
    assert round(1e10 * 2e-6 / 3600, 2) == 5.56
    assert round(math.sqrt(28_800 / 2e-6)) == 120_000
    assert 1e5 * 64 * 8 == 51.2e6 and 1e5 * 64 * 8 + 8e5 == 52e6
    assert round(5e9 * 2e-6 / 3600, 2) == 2.78
    assert round(1e10 * 8 / 2**30, 1) == 74.5
    assert 8 * 64 + 8 == 520 and math.isqrt(2**34 // 520) == 5747
    assert round(1000**2 * 16 / 2**20, 1) == 15.3
    assert math.isqrt(2**34 // 16) == 32_768
    assert round(math.sqrt(65 / 2), 2) == 5.70 and round(32_768 / 5747, 2) == 5.70
    assert round(5747**2 * 500e-9, 1) == 16.5 and round(32_768**2 * 10e-9, 1) == 10.7
    assert 8 * 2**30 // (16 * 10**5) == 5368
    assert 10**5 // 5000 == 20 and 16 * 5000 * 10**5 == 8e9 and 1e10 * 10e-9 == 100
    assert 8 * 2**30 // (520 * 10**5) == 165 and math.ceil(1e5 / 165) == 607
    assert 1e10 * 500e-9 == 5000 and round(5000 / 60) == 83
    assert round(2e-6 / 10e-9) == 200 and round((8e9 + 52e6) / 52e6) == 155


def test_numbers_quoted_are_in_the_solutions():
    for s in ("38\\,535\\,168", "5\\,747", "32\\,768", "5\\,368", "155", "607", "$20\\,000/100 = 200$"):
        assert s in SOL
