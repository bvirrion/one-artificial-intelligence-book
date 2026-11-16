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
    for h, measured in ((0.005, "0.1155"), (0.01, "0.1414"), (0.015, "0.2000")):
        assert f"{0.1 / math.sqrt(1 - h / (2 * 0.1 ** 2)):.4f}" == measured
    assert round(100 * (1 - 0.1385 / 0.1414), 1) == 2.1 and round(100 * (1 - 0.1149 / 0.1155), 1) == 0.5
    assert round(100 / math.sqrt(2 * 8000), 1) == 0.8
    assert f"{math.exp(2.9276 - 3.2520):.3f}" == "0.723"


def test_exercises_5_to_8_arithmetic():
    assert round(math.sqrt(2 * 0.005), 2) == 0.1 and round(math.sqrt(10) * 0.1, 2) == 0.32
    assert round(math.sqrt(50) * 0.1, 2) == 0.71 and round(4 * math.sin(math.pi / 8), 2) == 1.53
    assert round(math.sqrt(5 * 0.01), 2) == 0.22 and 72 / 8 == 9
    assert round(-0.11 - (-0.19), 2) == 0.08 and round(-0.63 - (-3.65), 2) == 3.02
    assert round(100 * 1558 / 4000) == 39


@pytest.mark.reference
def test_ring_exercises():
    text = run("pcd_settings.py")
    assert "buffer   256, reset 0.05, k 10: test log-likelihood -2.091; long chains: modes 5, near a cluster 0.350" in text
    assert "buffer 10000, reset 0.05, k 50: test log-likelihood -1.655" in text
    text = run("cd_k.py")
    assert "CD-1 : test log-likelihood -1.712" in text and "CD-50: test log-likelihood -0.850" in text
    text = run("alpha_sweep.py")
    assert "alpha 1.000: energy on data   -0.11, lowest   -0.19, highest    9.02; test log-likelihood -3.105" in text
    assert "alpha 0.001: energy on data   -0.63, lowest   -3.65, highest  278.22; test log-likelihood -0.864" in text
    text = run("short_k.py")
    assert "k  5: test log-likelihood -9.316; chains of k steps: modes 0, near 0.131; of 2,000: modes 4, near 0.192" in text
    assert "k 80: test log-likelihood -1.510; chains of k steps: modes 8, near 0.718; of 2,000: modes 6, near 0.768" in text


@pytest.mark.reference
def test_digit_classes():
    text = run("digit_classes.py")
    assert "flipped left-right: mean energy  0.009; P(test digit below it) 0.824" in text
    assert "inverted          : mean energy  0.773; P(test digit below it) 1.000" in text


@pytest.mark.reference
def test_problem():
    text = run("sampler_match.py")
    assert "CD-10: exact model draws vs ring 0.275, vs more exact draws 0.103; E(draws) - E(data) -0.21" in text
    assert "exact draws per cluster [370, 725, 488, 456, 354, 491, 405, 490]" in text
    assert "short-run: exact model draws vs ring 1.172, vs more exact draws 0.060" in text
    assert "1.138/0.151  1.076/0.306  0.514/0.832" in text
    assert "after 2,000 steps, per cluster [281, 26, 270, 38, 1156, 165, 471, 31]" in text
