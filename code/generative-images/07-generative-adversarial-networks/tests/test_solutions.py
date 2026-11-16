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
    assert round(0.931 / 0.069, 1) == 13.5 and round(0.99991 / 0.00009) == 11110
    assert round(2.61218 / 0.61658, 2) == 4.24 and round(0.13470 / 0.00002) == 6735


def test_exercise_6_norms():
    assert f"{math.sqrt(32):.1f}" == "5.7" and math.sqrt(64) == 8


def test_problem_arithmetic():
    assert f"{(math.log(4) - 0.611) / 2:.3f}" == "0.388"
    assert [round(1.5 - s, 2) for s in (-1, -2, -3, -4, -5, -6)] == [2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    assert round(-4 + 3.74, 2) == -0.26 and f"{math.exp(-2.2):.2f}" == "0.11"


@pytest.mark.reference
def test_exercise_scripts():
    text = run("one_d_steps.py")
    assert "1 D step(s): mean/sd every 500 steps 2.11/0.22 1.19/0.13 0.73/0.14 1.52/0.15 1.94/0.18" in text
    assert "1.89/0.17 1.04/0.15 0.84/0.09" in text
    assert "5 D step(s): mean/sd every 500 steps 1.49/0.49 1.49/0.52 1.44/0.50 1.52/0.46 1.49/0.45" in text
    text = run("latent_walk.py")
    assert "0.25       0.295                    0.545        0.239" in text
    assert "0.50       0.290                    0.345        0.228" in text
    assert "1.00       0.360                    0.140        0.283" in text
    text = run("nonsat_objective.py")
    for v in ("13.4592", "5.7008", "1.9017", "1.4286"):
        assert f"E_q[-log D*] {v};  KL(q||p) - 2 JS + log 4 + E_p log D* {v}" in text
    text = run("checker_over_training.py")
    assert "step  500: pattern 1.090" in text and "step 3000: pattern 1.032" in text
    assert "step 4000: pattern 1.019" in text


@pytest.mark.reference
def test_long_scripts():
    text = run("run_reader.py")
    assert "N(-4.0,1)      0.00038       0.01379               3.74        0.30866   5.50" in text
    assert "N(-5.0,1)      0.00009       0.00008               0.04        0.19527   6.50" in text
    assert "N(-6.0,1)      0.00009       0.00002               0.00        0.13470   7.50" in text
    text = run("collapse_seeds.py")
    assert "seed 0: modes 1 1 1 1; final D loss 0.403" in text
    assert "seed 1: modes 3 2 2 2; final D loss 0.609" in text
    assert "seed 2: modes 2 2 2 2; final D loss 0.601" in text
    assert text.count("modes 8 8 8 8") == 3 and "1.367" in text
