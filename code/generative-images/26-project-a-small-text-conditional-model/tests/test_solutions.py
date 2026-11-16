"""Every numerical answer in the solutions file: arithmetic here, exercise runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                          text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_calls_and_sizes():
    assert 25 * 2 == 50 and 3 * 32 * 32 == 3072 and 4 * 8 * 8 == 256 and 3072 // 256 == 12
    assert (32 * 32) // (8 * 8) == 16 and 16 ** 2 == 256


def test_exercise_2_captions():
    assert 2 * 6 * 4 * 9 == 432 and 2 * 4 * 9 == 72 and 432 - 72 == 360
    assert round((20_000 - 9_908) / 360) == 28


def test_exercise_3_standard_errors():
    se = math.sqrt(0.25 / 256)
    assert round(se, 3) == 0.031 and round(math.sqrt(2) * se, 3) == 0.044


def test_gpu_tier_ratio():
    assert round(3.5e17 / 5.1e13, -3) == 7000
    assert round(3.5e17 / 1e14 / 3600) == 1
    per_second = 3 * 2.64e7 * 64 / 0.193
    assert round(per_second / 1e10, 1) == 2.6 and round(3.5e17 / per_second / 86400 / 30) == 5


def test_problem_part_losses():
    rebuilt = {"count": 0.992, "colour": 0.996, "shape": 0.980, "place": 0.992}
    drawn = {"count": 0.977, "colour": 0.969, "shape": 0.953, "place": 0.965}
    assert {k: round(100 * (rebuilt[k] - drawn[k]), 1) for k in rebuilt} == {
        "count": 1.5, "colour": 2.7, "shape": 2.7, "place": 2.7}
    assert round(math.sqrt(0.95 * 0.05 / 256), 3) == 0.014


@pytest.mark.reference
def test_exercise_4_seeds():
    text = run("seeds.py")
    assert "seed 1: shape 0.949, place 0.977, all 0.941" in text
    assert "with every seed 212, with none 0, with some 44 of 256" in text


@pytest.mark.reference
def test_exercise_5_by_shape():
    text = run("by_shape.py")
    assert "triangle (32 captions): rebuilt 0.969, samples 0.938" in text
    assert "cross    (34 captions): rebuilt 1.000, samples 0.971" in text


@pytest.mark.reference
def test_exercise_6_no_guidance_card():
    text = run("no_guidance_card.py")
    assert "scale 1.0: all 0.676, count 0.934; Frechet 148.7, precision 0.910, recall 0.760" in text
