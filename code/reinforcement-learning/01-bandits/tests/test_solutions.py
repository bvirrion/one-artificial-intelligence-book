"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.integrate import quad
from scipy.stats import beta

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"
spec = importlib.util.spec_from_file_location("bandits_headlines", EXERCISES / "headlines.py")
sys.path.insert(0, str(EXERCISES))
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


def test_exercises_by_hand():
    assert 0.5 + (1 - 0.5) / 5 == 0.6 and 0.5 + 0.1 * 0.5 == 0.55
    assert 0.6 + 0.3 + 0 + 0 + 0.3 == pytest.approx(1.2)
    assert round(0.6 + math.sqrt(2 * math.log(100) / 50), 3) == 1.029
    assert round(0.4 + math.sqrt(2 * math.log(100) / 10), 3) == 1.360
    p = quad(lambda x: beta.pdf(x, 8, 4) * beta.cdf(x, 3, 3), 0, 1)[0]
    assert round(p, 3) == 0.758
    assert round(math.sqrt(math.log(100) / 2000), 3) == 0.048 and round(math.sqrt(math.log(10000) / 2000), 3) == 0.068
    assert round(0.8187 / 0.2745, 1) == 3.0


def test_exercise_6_arithmetic():
    assert round(0.774 * 0.05, 4) == 0.0387 and round(0.372 * 0.1, 4) == 0.0372 and round(0.088 * 0.8, 4) == 0.0704


def test_exercise_7_slopes():
    assert round((560.2 - 352.5) / math.log(10), 1) == 90.2


def test_problem_rule_and_bound():
    assert round(h.rule()) == 3863 and round(5 * h.rule()) == 19313
    assert round(h.bound(h.rule()), 1) == 932.5
    assert round(4 * (2 / 0.05) * (1 + math.log(100_000 * 0.05**2 / 2)), 1) == 932.5
    assert round(200 + 0.0235 * 4750, 1) == 311.6 and round(20 + 0.4725 * 99_500 * 0.05, 1) == 2370.7
    assert round(800 * math.log(2)) == 555 and round(3200 * math.log(31.25)) == 11014
    sd2 = 0.21 + 0.1875
    assert round(2 * sd2 / 0.05**2 * math.log(100_000 * 0.05**2 / (2 * sd2))) == 1829
    assert round(h.rule(gap=0.1)) == 1243 and round(h.rule(gap=0.01)) == 32189
    assert round(8 * 4 * math.log(1e5) / 0.05 + (1 + math.pi**2 / 3) * 4 * 0.05) == 7369
    assert round(1027.8 / 311.6, 1) == 3.3 and round(7369 / 1027.8, 1) == 7.2
    assert round(763.7 / 0.05 / 4) == 3818 and round(134.3 / 0.05 / 4) == 672


def test_explore_then_commit_falls_then_rises_with_test_length():
    assert h.explore_then_commit(1000, runs=1000)[0] < h.explore_then_commit(100, runs=1000)[0]
    assert h.explore_then_commit(1000, runs=1000)[0] < h.explore_then_commit(5000, runs=1000)[0]


@pytest.mark.reference
def test_problem_digits():
    assert round(h.explore_then_commit(1000)[0], 1) == 311.6
    assert round(h.explore_then_commit(100)[0], 1) == 2370.7
    assert round(h.explore_then_commit(1829)[0], 1) == 372.6
    assert round(h.explore_then_commit(1243)[0], 1) == 283.8
    out = run("headlines.py")
    for text in ("rule m* = 3863", "best m on the grid: 1000, regret 311.6", "UCB1      regret at 100000:  1027.8",
                 "Thompson  regret at 100000:   148.1", "first half 763.7, second half 715.2",
                 "first half 134.3, second half 1907.5"):
        assert text in out


@pytest.mark.reference
def test_exercise_scripts():
    out = run("stuck.py")
    assert "0.774 of runs" in out and "0.372 of runs" in out and "0.088 of runs" in out
    out = run("lai_robbins.py")
    assert "5.7" in out and "226.3" in out
    out = run("change_noise.py")
    assert "0.061" in out and "0.362" in out and "0.094" in out and "0.000" in out
    out = run("narrow_ucb.py")
    assert "x 1.00: regret at 1000 =  130.1" in out and "x 0.50: regret at 1000 =   57.1" in out
    assert "x 0.25: regret at 1000 =   23.5" in out
