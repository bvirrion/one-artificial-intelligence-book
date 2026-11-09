"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth13x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1():
    x, y = 2.0, 3.0
    assert np.array_equal(np.array([[1, 1], [y, x]]), np.array([[1, 1], [3, 2]]))


def test_ex2_shapes():
    assert (np.ones((2, 5)) @ np.ones((5, 3))).shape == (2, 3)
    with pytest.raises(ValueError):
        np.ones((5, 3)) @ np.ones((2, 5))


def test_ex4_ex5():
    m = load("bilinear")
    assert np.allclose(m.nudge(lambda v: v @ m.A @ m.y0, m.x0), m.A @ m.y0, atol=1e-8)
    assert np.allclose(m.nudge(lambda v: m.x0 @ m.A @ v, m.y0), m.A.T @ m.x0, atol=1e-8)
    a = np.array([1.0, 2.0, 0.5, -1.0])
    assert np.allclose(m.nudge(lambda v: (a @ v) ** 2, m.y0), 2 * (a @ m.y0) * a, atol=1e-8)


def test_ex6():
    m = load("matrix_grads")
    assert np.allclose(m.nudge(lambda W: (W * W).sum(), m.W0), 2 * m.W0, atol=1e-8)
    assert np.allclose(m.nudge(lambda W: np.trace(m.C0 @ W), m.W0), m.C0.T, atol=1e-8)


def test_ex7():
    m = load("penalty")
    for lam, size in ((0.0, 2.300), (1.0, 2.217), (100.0, 0.506)):
        w = m.solve(m.X0, m.y0, lam)
        assert np.linalg.norm(w) == pytest.approx(size, abs=0.001)
        assert np.abs(2 * m.X0.T @ (m.X0 @ w - m.y0) + 2 * lam * w).max() < 1e-12


def test_ex8():
    m = load("sweeps")
    assert m.operations([1000, 100, 100, 1]) == (110100, 110100000)
    assert m.operations([1, 100, 100, 1000]) == (110100000, 110100)
    rng = np.random.default_rng(3)
    widths = [3, 8, 8, 2]
    Js = [rng.normal(size=(widths[i + 1], widths[i])) for i in range(3)]
    full = Js[2] @ Js[1] @ Js[0]
    assert np.allclose(m.by_rows(Js, 2), full)
    assert np.allclose(m.by_columns(Js, 3), full)


def test_problem_hand_step():
    m = load("two_layer")
    GA, GB = m.grads(m.A0, m.B0, m.X0, m.Y0)
    assert np.array_equal(GA, np.array([[-2.0, -4.0], [4.0, 8.0]]))
    assert np.array_equal(GB, GA)
    A1, B1 = m.A0 - 0.01 * GA, m.B0 - 0.01 * GB
    assert np.allclose(A1 @ B1 @ m.X0, [1.194, 1.612])
    assert m.loss(A1, B1, m.X0, m.Y0) == pytest.approx(3.24818, abs=1e-5)
    assert m.fall(m.A0, m.B0, m.X0, m.Y0, 0.01)[1] == pytest.approx(2.0)


def test_problem_gap_is_second_order():
    m = load("two_layer")
    gaps = []
    for eta in (0.01, 0.005, 0.0025, 0.00125):
        actual, predicted = m.fall(m.A0, m.B0, m.X0, m.Y0, eta)
        gaps.append(predicted - actual)
    assert [round(gaps[i] / gaps[i + 1], 2) for i in range(3)] == [3.91, 3.95, 3.98]


def test_problem_flat_start():
    m = load("two_layer")
    Z = np.zeros((2, 2))
    GA, GB = m.grads(Z, Z, m.X0, m.Y0)
    assert m.loss(Z, Z, m.X0, m.Y0) == 4
    assert np.array_equal(GA, Z) and np.array_equal(GB, Z)


def test_problem_printed(capsys):
    runpy.run_path(str(CH / "exercises" / "two_layer.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "best eta on a grid of 100: 0.061  its fall: 4.9999" in out
    assert "A then B, new L: 3.361439" in out
    assert "start of size 0.0: L at steps 0, 100, 200, 300: [4.0, 4.0, 4.0, 4.0]" in out
    assert "start of size 0.001: L at steps 0, 100, 200, 300: [4.0, 0.0002, 0.0, 0.0]" in out
    assert "start of size 0.1: L at steps 0, 100, 200, 300: [4.0575, 0.0, 0.0, 0.0]" in out
