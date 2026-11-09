"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth05x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1():
    assert np.allclose(np.linalg.solve([[1.0, 2.0], [3.0, 4.0]], [5.0, 11.0]), [1, 2])


def test_ex2():
    assert np.linalg.matrix_rank(np.array([[1, 2], [3, 6]])) == 1
    assert np.linalg.matrix_rank(np.array([[1, 0, 1], [0, 1, 1]])) == 2
    M = np.array([[1, 1], [1, 2], [1, 3]])
    assert np.linalg.matrix_rank(M) == 2
    assert np.linalg.matrix_rank(np.column_stack([M, [1, 2, 4]])) == 3


def test_ex3():
    a, y = np.ones(3), np.array([2.0, 0.0, 4.0])
    assert (a @ y) / (a @ a) == 2
    assert (y - 2 * a).tolist() == [0, -2, 2]


def test_ex4():
    r = np.random.default_rng(0)
    x, y = r.normal(size=30), r.normal(size=30)
    X = np.column_stack([np.ones(30), x])
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    assert (y - X @ w).sum() == pytest.approx(0, abs=1e-12)
    assert w[0] + w[1] * x.mean() == pytest.approx(y.mean())


def test_ex5(capsys):
    m = load("scale_feature")
    capsys.readouterr()
    assert m.wa[1] == pytest.approx(0.752336, abs=1e-6)
    assert m.wb[1] == pytest.approx(0.000752336, abs=1e-9)
    assert np.linalg.cond(m.A.T @ m.A) == pytest.approx(161, abs=1)
    assert np.linalg.cond(m.B.T @ m.B) == pytest.approx(1.55e8, rel=0.01)
    assert np.abs(m.A @ m.wa - m.B @ m.wb).max() < 1e-13


def test_ex6():
    y = np.array([1.0, 2.0, 6.0])
    v = np.array([1.0, 1.0, 2.0])
    cs = np.linspace(0, 7, 7001)
    assert cs[np.argmin([(v * (y - c) ** 2).sum() for c in cs])] == pytest.approx((v @ y) / v.sum(), abs=1e-3)


def test_ex7():
    X = np.random.default_rng(0).normal(size=(12, 3))
    P = X @ np.linalg.inv(X.T @ X) @ X.T
    assert np.trace(P) == pytest.approx(3)
    assert np.allclose(X.T @ (np.eye(12) - P), 0)


@pytest.mark.reference
def test_ex8_digits(capsys):
    load("normal_vs_lstsq")
    out = capsys.readouterr().out
    for row in ("3    1.19e+02    4.02e-14    4.66e-15", "13    3.92e+09    1.09e+01    1.08e-07"):
        assert row in out


def test_ex8_shape(capsys):
    load("normal_vs_lstsq")
    lines = capsys.readouterr().out.strip().split("\n")[1:]
    assert float(lines[-1].split()[2]) > 1e-3
    assert float(lines[-1].split()[3]) < 1e-5


def test_problem_hand_fit():
    m = load("leverage")
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 3.0, 2.0, 5.0])
    X = np.column_stack([np.ones(4), x])
    w, r, h = m.fit_and_leverage(X, y)
    assert np.allclose(w, [1.1, 1.1])
    assert np.allclose(r, [-0.1, 0.8, -1.3, 0.6])
    assert np.allclose(h, [0.7, 0.3, 0.3, 0.7])
    assert np.allclose(1 / 4 + (x - 1.5) ** 2 / 5, h)
    assert np.allclose(X.T @ r, 0)


def test_problem_second_dataset():
    m = load("leverage")
    rng = np.random.default_rng(3)
    Z = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    v = rng.normal(size=30)
    _, _, h = m.fit_and_leverage(Z, v)
    assert h.sum() == pytest.approx(4.0)
    assert h.max() == pytest.approx(0.3155, abs=1e-4)
    assert h.min() >= 0 and h.max() <= 1


@pytest.mark.parametrize("far,lev,res", [(3.0, 0.7, 0.6), (10.0, 0.976096, -0.035857), (100.0, 0.999796, -0.009486), (1000.0, 0.999998, -0.000995)])
def test_problem_pull(far, lev, res):
    m = load("leverage")
    y = np.array([1.0, 3.0, 2.0, 5.0])
    X = np.column_stack([np.ones(4), [0.0, 1.0, 2.0, far]])
    _, r, h = m.fit_and_leverage(X, y)
    assert h[3] == pytest.approx(lev, abs=1e-6)
    assert r[3] == pytest.approx(res, abs=1e-6)
    assert h.sum() == pytest.approx(2.0)


def test_problem_left_out_identity():
    m = load("leverage")
    y = np.array([1.0, 3.0, 2.0, 5.0])
    X = np.column_stack([np.ones(4), [0.0, 1.0, 2.0, 3.0]])
    _, r, h = m.fit_and_leverage(X, y)
    assert np.allclose(r / (1 - h), [-1 / 3, 8 / 7, -13 / 7, 2.0])
    for i in range(4):
        keep = np.arange(4) != i
        wi = np.linalg.solve(X[keep].T @ X[keep], X[keep].T @ y[keep])
        assert y[i] - X[i] @ wi == pytest.approx(r[i] / (1 - h[i]))
