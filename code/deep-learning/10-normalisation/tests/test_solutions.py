"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def test_exercise_1():
    assert 3 * (1 - 0.9**10) == pytest.approx(1.954, abs=5e-4)
    assert 3 * (1 - 0.9**30) == pytest.approx(2.873, abs=5e-4)
    text = out("s04_running")
    assert "running mean 2.037" in text and "running mean 2.846" in text


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercises_2_to_6():
    assert "learned  128" in run("count.py") and "'running_var': (64,)" in run("count.py")
    text = run("unbiased.py")
    assert "5.25" in text and "7.0" in text and "1.0" in text
    assert "1.2e-07" in run("fold.py")
    text = run("group_extremes.py")
    assert "0.0e+00" in text and "2.4e-07" in text
    text = run("batch_stats_eval.py")
    assert "accuracy 0.982" in text and "accuracy 0.081" in text and "[8]" in text and "when training" in text


@pytest.mark.reference
def test_exercises_7_and_8():
    text = run("freeze_stats.py")
    assert "0.830" in text and "moving 0.680, frozen 0.687" in text and "moving 0.616, frozen 0.678" in text
    text = run("sorted_other_norms.py")
    assert "0.659" in text and "0.100" in text and "0.676" in text


def test_problem_formulas():
    sigma = 0.367
    assert sigma * math.sqrt(1) / 2 == pytest.approx(0.1835, abs=5e-5)
    assert sigma * math.sqrt(7) / 8 == pytest.approx(0.121, abs=5e-4)
    assert sigma * math.sqrt(255) / 256 == pytest.approx(0.0229, abs=5e-5)
    assert min(n for n in range(2, 100) if math.sqrt((n - 1) / n) >= 0.95) == 11
    assert 0.2633 / 0.0556 == pytest.approx(4.74, abs=0.01) and 0.1876 / 0.0498 == pytest.approx(3.77, abs=0.01)
    assert 0.0894 / 0.367 == pytest.approx(0.244, abs=5e-4)


def test_problem_table():
    text = run("batch_dependence.py")
    for value in ("0.1843", "0.1238", "0.0223", "0.9719", "0.2633", "0.0556", "1.0039", "0.3929", "0.1876", "0.0498",
                  "0.0433", "0.0347"):
        assert value in text
    assert re.search(r"sigma 0\.367", text)
