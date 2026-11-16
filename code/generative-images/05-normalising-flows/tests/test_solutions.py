"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def test_exercise_1_densities():
    a = math.atanh(0.9)
    assert f"{phi(0):.3f}" == "0.399" and f"{a:.3f}" == "1.472" and f"{phi(a) / 0.19:.3f}" == "0.710"
    assert f"{phi(1) / 4:.3f}" == "0.060"
    y = 0.5
    for _ in range(200):
        y = math.tanh(2 * y)
    assert f"{y:.3f}" == "0.958" and f"{phi(2 * y) / (1 - y * y):.3f}" == "0.767"
    assert f"{math.erfc(1.9 / math.sqrt(2)) * 100:.1f}" == "5.7"
    assert f"{1 - math.tanh(1.9):.2f}" == "0.04"


def test_exercise_2_and_3():
    assert f"{1 / (2 * math.pi) / 3:.4f}" == "0.0531" and f"{1 / (2 * math.pi):.4f}" == "0.1592"
    assert 32 * 32 == 1024 and 3 * 32 * 32 == 3072 and f"{1024 * math.log(2):.1f}" == "709.8"
    assert (3072 / 1024) ** 3 * 80 == 2160


def test_exercise_4_and_7_differences():
    assert [round(b - a, 2) for a, b in ((-1.547, -1.094), (-1.094, -0.731), (-0.731, -0.633))] == \
        [0.45, 0.36, 0.1]
    assert round(-0.315 + 0.633, 2) == 0.32
    assert f"{2.2121 - 2.1127:.2f}" == "0.10" and f"{64 * (2.2121 - 2.1127):.1f}" == "6.4"
    assert round(2.113 - 1.801, 2) == 0.31


def test_problem_arithmetic():
    assert round(2.212 - 1.801, 3) == 0.411 and f"{64 * 0.411:.1f}" == "26.3"
    assert round(100 * 81168 / 99473) == 82
    assert round(1833 / 18.7) == 98 and 256 * 256 * 3 == 196608
    assert 147584 / 36896 == 4
    off = [round(1 - q, 3) for q in (0.441, 0.658)] + [0.165, 0.118, 0.108]
    assert off == [0.559, 0.342, 0.165, 0.118, 0.108]
    assert [round(a - b, 3) for a, b in zip(off, off[1:], strict=False)] == [0.217, 0.177, 0.047, 0.01]
    assert math.ceil(20 / 4) == 5
    assert 7.5 < 1e6 * 1833 / 64 / 3.6e6 < 8.5 and 4.5 < 1e6 * 18.7 / 64 / 6e4 < 5.5
    assert 0.35 < 24.4 / 64 < 0.45 and 0.45 < 29.8 / 64 < 0.5


@pytest.mark.reference
def test_exercise_scripts():
    text = run("layers.py")
    for line in ("     2               -1.547                          0.441",
                 "    16               -0.633                          0.882", "true density: -0.315"):
        assert line in text
    text = run("temperature.py")
    assert "0.6      6                          0.856" in text and "0.4      5                          0.851" in text
    text = run("invertible.py")
    assert "inside radius 1: from -0.8 to 0.8; elsewhere from -0.5 to 12.6" in text
    text = run("mixture_base.py")
    assert "mixture base   test log-likelihood -0.538, samples within 3 sd of a mode 0.892" in text


@pytest.mark.reference
def test_image_scripts():
    text = run("dequant_bound.py")
    assert "k = 64: mean of draws 2.2123, log-mean-exp 2.1127 bits per pixel" in text
    text = run("ledger.py")
    assert "flow: 2.212 bits per pixel, 81168 parameters" in text
    assert "ring, 32 layers: 147584 parameters, 0.108 of samples off the clusters" in text
    score, draw = map(float, re.search(r"scoring ([\d.]+) ms .*sampling ([\d.]+) ms", text).groups())
    assert score < 300 and draw < 300
