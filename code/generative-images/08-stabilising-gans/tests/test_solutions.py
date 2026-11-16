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
    assert f"{math.sqrt(2 / math.pi):.4f}" == "0.7979"
    assert f"{1.008 * 1.016 * 1.000:.3f}" == "1.024"
    assert round(100 * 0.401 / 1.024) == 39 and round(100 * 0.234 / 1.024) == 23


def test_problem_arithmetic():
    assert round(100 * (1 - 0.459 / 0.630)) == 27 and round(0.459 - 0.630, 3) == -0.171
    assert round(0.459 / 1.335, 3) == 0.344


@pytest.mark.reference
def test_exercise_scripts():
    text = run("sliced.py")
    assert "  1 directions: turned ring 0.081 0.411 0.201 0.061 0.161;  two samples of the ring 0.078" in text
    assert "256 directions: turned ring 0.282 0.287 0.283 0.270 0.276;  two samples of the ring 0.100" in text
    text = run("one_sided.py")
    assert "weight  1.0, two-sided: estimate 0.972; |grad f| mean 1.295, max 1.721" in text
    assert "weight 10.0, two-sided: estimate 0.459; |grad f| mean 1.021, max 1.335" in text
    assert "weight 10.0, one-sided: estimate 0.653; |grad f| mean 0.864, max 1.096" in text


@pytest.mark.reference
def test_long_scripts():
    text = run("constraint_ledger.py")
    assert "clipping 0.01        0.000 -0.630            0.089 -0.541" in text
    assert "gradient penalty     0.459 -0.171            0.344 -0.286" in text
    assert "spectral norm        0.093 -0.537            0.233 -0.397" in text
    assert "WGAN-GP           8 8 8" in text and "R1, 0.1           8 8 7" in text
    text = run("feature_matching.py")
    assert "feature matching: modes every 1,000 steps 0 0 2 6 ; on a cluster 0.28" in text
    text = run("critic_steps.py")
    assert "1 critic step(s): modes every 500 steps 0 0 0 1 ; on a cluster 0.17" in text
    assert "5 critic step(s): modes every 500 steps 0 0 0 6 ; on a cluster 0.29" in text


@pytest.mark.reference
def test_truncation_classes():
    text = run("truncation_classes.py")
    assert "1.00        0     191       0      56      42      79      13      66      53       0" in text
    assert "0.00        0       0       0     500       0       0       0       0       0       0" in text
    assert round(100 * 16640 / 40529) == 41 and 4000 * 64 == 256000
