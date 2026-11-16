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


def test_arithmetic():
    assert round(math.sqrt(2 * 0.005 * 0.05 ** 2 * 100), 3) == 0.05
    assert round((3 / 0.05) ** (1 / 9), 2) == 1.58 and round((10 / 0.05) ** (1 / 9), 2) == 1.80
    k_to, k_from = 33 / (2000 * 20000), 11 / (2000 * 20000)
    assert abs(k_to * 1e7 - 8.3) < 0.051 and abs(k_from * 1e7 - 2.8) < 0.051 and 33 / 44 == 0.75
    assert round(1 / (k_to + k_from), -5) == 900000
    assert round(math.log(8) / (k_to + k_from) / 1e6, 1) == 1.9
    assert round(0.75 - 0.24 * math.exp(-(k_to + k_from) * 100000), 3) == 0.535
    assert round(math.sqrt(2 * 0.02 * 0.05 ** 2 * 500), 2) == 0.22
    assert [round(60 ** (1 / (n - 1)), 2) for n in (2, 3, 5, 10, 20)] == [60.0, 7.75, 2.78, 1.58, 1.24]
    assert round(0.779 - 0.733, 3) == 0.046


@pytest.mark.reference
def test_fast_exercises():
    text = run("projections.py")
    assert "exact trace loss -0.0072" in text
    assert "gaussian,  1 projections: mean -0.0069, sd over draws 0.0076" in text
    assert "signs   , 16 projections: mean -0.0070, sd over draws 0.0012" in text
    text = run("crossings.py")
    assert "33 crossings to the left, 11 to the right" in text


@pytest.mark.reference
def test_training_exercises():
    text = run("step_size.py")
    assert "eps 0.005: two modes, left share 0.660; ring: modes 8, near a cluster 0.517" in text
    assert "eps 0.080: two modes, left share 0.769; ring: modes 8, near a cluster 0.978" in text
    text = run("sigma_max.py")
    assert "sigma_max  0.3: left share 0.536" in text and "sigma_max 10.0: left share 0.737" in text
    text = run("separate.py")
    assert "separate: error at sigma 0.05 by distance 0.105 0.124 0.180" in text
    assert "shared network, annealed:    left share 0.779" in text


@pytest.mark.reference
def test_problem():
    text = run("levels_count.py")
    assert "L  2 ( 500 steps each): two modes, left share 0.599; ring: modes 8, near 0.309, counts 130 to 184" in text
    assert "L 10 ( 100 steps each): two modes, left share 0.756; ring: modes 8, near 0.921, counts 391 to 527" in text
