"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/16-convolutions.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def out_size(n, k, s=1, p=0, d=1):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def test_exercises_1_and_2():
    text = run("out_sizes.py")
    for n, k, s, p, d, want in ((32, 5, 1, 0, 1, 28), (32, 5, 2, 2, 1, 16), (32, 3, 1, 2, 2, 32), (28, 7, 3, 3, 1, 10),
                                (9, 3, 2, 0, 3, 2)):
        assert out_size(n, k, s, p, d) == want
        assert f"formula {want:2d}, conv2d {want:2d}" in text
    text = run("params.py")
    assert "convolution 2320 parameters; dense 157,364,480 parameters; ratio 67,830" in text
    assert "multiply-adds per image: convolution 1,806,336, dense 157,351,936" in text
    assert "which is 67\\,830 times more" in SOL and "87 times more" in SOL and round(157_351_936 / 1_806_336) == 87


def test_exercises_3_and_5():
    text = run("field_stack.py")
    for line in ("three 3x3            formula  7  measured  7  parameters 6960",
                 "one 7x7              formula  7  measured  7  parameters 12560",
                 "3x3, stride 2, 3x3   formula  7  measured  7  parameters 4640"):
        assert line in text
    assert "cost 55\\,\\% of one $7\\times7$" in SOL and round(100 * 6960 / 12560) == 55
    text = run("flatten_fixes.py")
    assert "measure once    output (64, 10)   head parameters 2890" in text
    assert "global average  output (64, 10)   head parameters 330" in text
    assert "LazyLinear      on 36 x 36: mat1 and mat2 shapes cannot be multiplied (1x512 and 288x10)" in text
    assert "global average  on 36 x 36: output (1, 10)" in text


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercises_7_and_8():
    text = run("erf_growth.py")
    assert "n  2  theoretical field   5  spread of the gradient  1.06" in text
    assert "n 32  theoretical field  65  spread of the gradient  4.46" in text and "share of the field 0.14" in text
    ratios = [float(line.split("spread / sqrt(n)")[1].split()[0]) for line in text.splitlines()]
    assert all(0.75 <= r <= 0.85 for r in ratios) and abs(math.sqrt(2 / 3) - 0.82) < 0.01
    text = run("conv_backward.py")
    assert "weight gradient: largest difference 2.1e-05" in text and "input gradient:  largest difference 4.8e-06" in text
    assert "input gradient as a transposed convolution: 0.0e+00" in text


def test_weekend_problem():
    text = run("budget.py")
    for line in ("A plain    formula  33   measured  33   parameters  34960   output side 32   central 16 x 16 share 0.88",
                 "B pooled   formula  38   measured  38   parameters   7120   output side  4   central 16 x 16 share 0.31",
                 "C dilated  formula  33   measured  33   parameters   9440   output side 32   central 16 x 16 share 0.33",
                 "D strided  formula  63   measured  63   parameters   9440   output side  1   central 16 x 16 share 0.07",
                 "a dense layer to 16 maps of 32 x 32: 16,793,600"):
        assert line in text
    assert 160 + 15 * 2320 == 34960 and 160 + 3 * 2320 == 7120 and 160 + 4 * 2320 == 9440
    assert [round(256 / r**2, 3) for r in (33, 38, 63)] == [0.235, 0.177, 0.064]
    assert [round(s / a, 2) for s, a in ((0.31, 256 / 38**2), (0.33, 256 / 33**2), (0.88, 256 / 33**2))] == [1.75, 1.4, 3.74]
    a = 16 * 9 * 1024 + 15 * 16 * 16 * 9 * 1024
    c = 16 * 9 * 1024 + 4 * 16 * 16 * 9 * 1024
    b = 16 * 9 * 1024 + 16 * 16 * 9 * 256 + 16 * 16 * 9 * 64 + 16 * 16 * 9 * 16
    d = 16 * 9 * 256 + 16 * 16 * 9 * (64 + 16 + 4 + 1)
    assert round(a / 1e6, 1) == 35.5 and round(c / 1e6, 1) == 9.6 and round(b / 1e6, 2) == 0.92 and round(d / 1e6, 2) == 0.23
    assert "about 1\\,779 times fewer" in SOL and round(16_793_600 / 9440) == 1779
    assert "$64 \\times 128 \\times 9 + 128 = 73\\,856$" in SOL and 64 * 128 * 9 + 128 == 73856 and out_size(56, 3, 2, 1) == 28


@pytest.mark.reference
def test_exercises_4_and_6():
    text = run("shift_train.py")
    assert "none   test acc 0.830 +- 0.008  test loss 0.593 +- 0.029" in text
    assert "shift  test acc 0.813 +- 0.005  test loss 0.527 +- 0.015" in text
    assert round(0.017 / math.sqrt(0.008**2 / 3 + 0.005**2 / 3), 1) == 3.1
    assert round(0.066 / math.sqrt(0.029**2 / 3 + 0.015**2 / 3), 1) == 3.5
    text = run("stride_vs_pool.py")
    assert "max pooling  seed 0  shift 0-4: 0.858 0.832 0.726 0.434 0.297" in text
    assert "stride 2     seed 1  shift 0-4: 0.844 0.792 0.619 0.372 0.275" in text
