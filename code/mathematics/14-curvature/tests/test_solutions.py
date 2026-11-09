"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth14x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1_ex2():
    h = 1e-4
    assert ((2 + h) ** 3 - 2 * 8 + (2 - h) ** 3) / h ** 2 == pytest.approx(12, abs=1e-5)
    assert math.exp(0.1) - 1.105 == pytest.approx(1.71e-4, abs=1e-6)
    assert 0.1 ** 3 / 6 == pytest.approx(1.67e-4, abs=1e-6)


def test_ex4():
    m = load("critical")
    assert np.allclose(np.linalg.eigvalsh(m.hess(1.0, 0.0)), [2, 6])
    assert np.allclose(np.linalg.eigvalsh(m.hess(-1.0, 0.0)), [-6, 2])


def test_ex5(capsys):
    runpy.run_path(str(CH / "exercises" / "second_h.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "best h on the grid: 1.6e-04, error 1.7e-09" in out
    assert "1/4: 1.2e-04" in out


def test_ex6():
    m = load("newton_root")
    errors = [e for _, e in m.run()]
    assert errors[1] == pytest.approx(7.3e-2, abs=1e-3)
    assert errors[4] == pytest.approx(1.2e-10, abs=1e-11)
    for i in (2, 3):
        assert errors[i + 1] / errors[i] ** 2 == pytest.approx(0.8, abs=0.05)


def test_ex7(capsys):
    runpy.run_path(str(CH / "exercises" / "hvp_exact.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "forming H 24000000  one product 120000" in out
    assert "h = 1e-01: gap 5.6e-12" in out
    assert "h = 1e-12: gap 6.7e-01" in out


def test_ex8():
    m = load("exact_step")
    assert m.count(lambda g: 2 / 101) == 346
    assert m.count(m.best_along) == 4
    assert m.count(m.best_along, (1.0, 0.01)) == 346


def test_problem_part_one_and_two():
    m = load("step_limit")
    assert m.threshold(np.array([[5.0]]), np.array([1.0])) == pytest.approx(0.4, abs=1e-6)
    H, _ = m.bowl([1.0, 5.0, 20.0])
    assert np.linalg.eigvalsh(H)[-1] == pytest.approx(20)
    assert math.log(1e-3) / math.log(0.9) == pytest.approx(65.6, abs=0.1)


def test_problem_part_four():
    m = load("step_limit")
    for x0, limit in ((0.5, 2.0), (1.0, 0.5), (2.0, 0.125), (4.0, 0.03125)):
        found = m.quartic_threshold(x0)
        assert found == pytest.approx(limit, rel=1e-6)
        assert found * 12 * x0 ** 2 / 2 == pytest.approx(3, rel=1e-6)


@pytest.mark.reference
def test_problem_printed(capsys):
    runpy.run_path(str(CH / "exercises" / "step_limit.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "random start: 0.100009" in out
    assert "eigenvector of  1.0: 0.101514" in out
    assert "eigenvector of  5.0: 0.114509" in out
    assert "first axis: 2.0" in out
