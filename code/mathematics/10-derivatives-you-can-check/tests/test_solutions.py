"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth10x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1_ex3():
    assert ((3 + 0.5) ** 2 - 9) / 0.5 == pytest.approx(6.5)
    f = lambda x: 2 * x ** 2 + 3 * x + 1  # noqa: E731
    assert (f(1 + 0.7) - f(1 - 0.7)) / 1.4 == pytest.approx(7)


def test_ex4():
    eps = 2.0 ** -52
    h = 2 * math.sqrt(eps)
    assert h == pytest.approx(3e-8, rel=0.01)
    assert h / 2 * math.sin(1) + 2 * eps * math.sin(1) / h == pytest.approx(2.5e-8, rel=0.01)


def test_ex5():
    f = lambda x: x ** x  # noqa: E731
    assert (f(2 + 1e-5) - f(2 - 1e-5)) / 2e-5 == pytest.approx(6.7726, abs=1e-4)
    assert 4 * (math.log(2) + 1) == pytest.approx(6.7726, abs=1e-4)


def test_ex6_ex7(capsys):
    load("complex_step")
    out = capsys.readouterr().out
    assert "1e-08       1.02e-08            4.44e-16" in out
    assert "1e-100       2.84e+00            4.44e-16" in out
    load("richardson")
    out = capsys.readouterr().out
    assert "1e-01       9.00e-04        1.13e-07" in out
    assert "1e-02       9.00e-06        1.13e-11" in out
    assert "1e-03       9.01e-08        3.54e-14" in out
    assert "1e-04       9.00e-10        1.07e-12" in out


def test_ex8():
    m = load("kink_check")
    rng = np.random.default_rng(0)
    assert m.failure_rate(1.0, 1e-3, rng, n=200_000) == pytest.approx(7.98e-4, rel=0.25)
    assert m.failure_rate(1e-5, 1e-5, rng, n=200_000) == pytest.approx(0.683, abs=0.01)


@pytest.mark.reference
def test_ex8_digits(capsys):
    runpy.run_path(str(CH / "exercises" / "kink_check.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "1e+00    1e-05   8.00e-06   7.98e-06" in out
    assert "1e-05    1e-05   6.82e-01   7.98e-01" in out


def test_problem_prediction():
    m = load("best_h")
    assert m.predicted_h(math.sin(1), math.cos(1)) == pytest.approx(1.01e-5, rel=0.01)
    assert m.predicted_error(1.01e-5, math.sin(1), math.cos(1)) == pytest.approx(2.77e-11, rel=0.02)
    assert m.predicted_h(math.e, math.e) == pytest.approx(8.73e-6, rel=0.01)
    h = m.predicted_h(1.0, 1.0)
    assert m.predicted_error(h, 1.0, 1.0) == pytest.approx(h * h / 2, rel=1e-9)


@pytest.mark.reference
def test_problem_table(capsys):
    runpy.run_path(str(CH / "exercises" / "best_h.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "sin at 1   1.01e-05    2.77e-11   5.62e-06     5.05e-12" in out
    assert "exp at 1   8.73e-06    1.04e-10   4.22e-06     2.21e-11" in out
    assert "exp at 10   8.73e-06    8.40e-07   1.33e-05     9.12e-07" in out
    assert "error at the rule-of-thumb h = 6e-6: 3.54e-10" in out
    assert "h = (9 eps / 4)^(1/5) = 8.70e-04, error 1.25e-12" in out
    assert "x^2 at 3: error at h = 6e-6: 4.95e-11  at h = 1: 0.00e+00" in out
    assert 9.12e-7 / math.exp(10) == pytest.approx(4.1e-11, rel=0.02)
    assert 2.21e-11 / math.e == pytest.approx(8.1e-12, rel=0.02)
    assert 3.54e-10 / 1.25e-12 == pytest.approx(283, abs=1)


def test_problem_cubic_zero_third():
    assert 60 * 1.0 ** 2 - 60 == 0
    assert 5 * 4 * 3 * 2 == 120
