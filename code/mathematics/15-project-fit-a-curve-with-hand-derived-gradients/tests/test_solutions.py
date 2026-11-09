"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth15x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex2():
    t = 1960 + np.arange(720) / 12
    T = (t - 1990) / 10
    assert (t ** 4).mean() / (T ** 4).mean() == pytest.approx(9.7e11, rel=0.02)


def test_ex4_stable_side():
    m = load("factor_limit")
    assert m.final(0.05) == pytest.approx(0.0008613, abs=1e-6)
    assert m.final(0.02) == pytest.approx(0.0009571, abs=1e-6)


def test_ex4_unstable_side():
    m = load("factor_limit")
    assert not m.final(0.06) < 1
    assert not m.final(0.07) < 1


def test_ex6(capsys):
    runpy.run_path(str(CH / "exercises" / "blind_spot.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "all zeros: largest gap 8.0e-11" in out
    assert "A = 0, the rest random: largest gap 2.0e-10" in out
    assert "all random: largest gap 1.4e-01  worst entry phi" in out


def test_ex7_identity():
    m = load("why_zero")
    assert m.best_amplitude(1.0004, 1.0004) == pytest.approx(0.3004)
    assert abs(m.best_amplitude(-0.5703, 1.0004)) < 1e-3


@pytest.mark.reference
def test_ex5(capsys):
    runpy.run_path(str(CH / "exercises" / "second_harmonic.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "one random point: 1.7e-09" in out
    assert "second harmonic amplitude in the original units: 0.0055; first 3.0042" in out


@pytest.mark.reference
def test_ex7_run():
    m = load("why_zero")
    q = m.run()
    assert q[4] == pytest.approx(-0.5703, abs=1e-3)


@pytest.mark.reference
def test_ex8(capsys):
    runpy.run_path(str(CH / "exercises" / "more_mutants.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "0.0014384" in out
    assert "0.00086134" in out
    assert "16.034" in out
    assert "0.62687" in out
    assert out.count("True") == 4


def test_problem_solve():
    m = load("linear")
    X, w = m.solve()
    assert w.round(5).tolist() == [-1.99938, 1.60002, 0.12022, 0.16222, 0.25286]
    e = X @ w - m.Y
    best = (e ** 2).mean()
    assert best == pytest.approx(0.00086134, abs=1e-8)
    A, phi = math.hypot(w[3], w[4]), math.atan2(w[4], w[3])
    assert (A, phi) == pytest.approx((0.30042, 1.00039), abs=1e-5)
    a, b, c = w[:3]
    assert m.loss(np.array([a, b, c, -A, phi + math.pi])) == pytest.approx(best, rel=1e-12)
    assert np.linalg.cond(X) == pytest.approx(6.3, abs=0.05)


@pytest.mark.reference
def test_problem_steps():
    m = load("linear")
    X, w = m.solve()
    best = ((X @ w - m.Y) ** 2).mean()
    assert m.steps_to_within(1.1 * best) == 2030
    assert m.steps_to_within(1.01 * best) == 2668
    assert m.steps_to_within(1.001 * best) == 3305
