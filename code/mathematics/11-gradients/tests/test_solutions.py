"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth11x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1_ex3():
    assert (3 * 1 * 4, 2 * 1 * 2) == (12, 4)
    g = np.array([3.0, 4.0])
    for u, slope in (((1, 0), 3), ((0.6, 0.8), 5), ((-0.8, 0.6), 0), ((-0.6, -0.8), -5)):
        assert g @ np.array(u) == pytest.approx(slope)


def test_ex6(capsys):
    runpy.run_path(str(CH / "exercises" / "forward_grad.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "forward 101  central 200" in out
    assert "forward 6.10e-07, central 2.89e-10" in out


def test_ex7():
    m = load("all_directions")
    assert m.slope_along(math.radians(30)) == pytest.approx(1.5, abs=1e-5)
    assert m.slope_along(math.radians(45)) == pytest.approx(0.7071, abs=1e-3)
    assert m.slope_along(0.0) == 0
    assert m.f(1e-5, 1e-10) == pytest.approx(0.5)


def test_ex8(capsys):
    runpy.run_path(str(CH / "exercises" / "scaled_step.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "2/(2 + 200): 691" in out
    assert "factor 0.5: 1" in out


def test_problem_formulas():
    m = load("hiking")
    assert m.exact(2) == pytest.approx(2 / math.pi)
    assert m.exact(10) == pytest.approx(0.25869, abs=1e-5)
    assert m.approx(100) == pytest.approx(0.07979, abs=1e-5)
    assert 1 / m.approx(10 ** 6) == pytest.approx(1253.3, abs=0.1)
    assert m.descent_gradient_fixed(10) == 11
    assert (0.56419 - 2 / math.pi) / (2 / math.pi) == pytest.approx(-0.114, abs=0.002)


def test_problem_q12():
    t, dot = 0.05, 0.02524
    assert 2 * t * dot == pytest.approx(t * t, rel=0.02)


@pytest.mark.reference
def test_problem_table(capsys):
    runpy.run_path(str(CH / "exercises" / "hiking.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "2    0.63697    0.63662       0.56419       1.8" in out
    assert "10000    0.00778    0.00798       0.00798     125.3" in out
    assert "2        10     16.4     1.6         1.6" in out
    assert "1000        11   2659.2   241.7        39.6" in out
