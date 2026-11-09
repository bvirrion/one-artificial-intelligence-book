"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth06x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex2_ex3():
    assert np.allclose(np.linalg.eigvalsh(np.array([[2.0, 1.0], [1.0, 2.0]])), [1, 3])
    v = np.linalg.eigvalsh(np.array([[2.0, 1.0], [1.0, 3.0]]))
    assert v.sum() == pytest.approx(5) and v.prod() == pytest.approx(5)


def test_ex4_ex6():
    r = np.random.default_rng(0)
    X = r.normal(size=(4, 7))
    w, V = np.linalg.eigh(X.T @ X)
    u = X @ V[:, -1]
    assert np.allclose(X @ X.T @ u, w[-1] * u)


def test_ex5(capsys):
    load("inverse_iteration")
    out = capsys.readouterr().out
    for s in ("shift 0.0: Rayleigh 1.330336", "shift 3.0: Rayleigh 3.423112", "shift 8.0: Rayleigh 7.246551"):
        assert s in out


def test_ex8(capsys):
    load("fibonacci")
    out = capsys.readouterr().out
    assert "first wrong k: {'formula': 71, 'eigh': 71}" in out
    assert "k = 79" in out
    assert "phi: 1.618034" in out


def test_problem_prediction_q2():
    assert np.log(1e6) / np.log((5 + 5 ** 0.5) / (5 - 5 ** 0.5)) == pytest.approx(14.4, abs=0.05)
    assert np.log(1e6) / np.log(1 / 0.99) == pytest.approx(1375, abs=1)


@pytest.mark.reference
def test_problem_table(capsys):
    m = load("budget")
    rng = np.random.default_rng(0)
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    B = np.array([[4.0, 1.0], [1.0, 3.5]])
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    C = Q @ np.diag([10.0, 9.9, 5.0, 2.0, 1.0]) @ Q.T
    expected = {"A": (14.4, 15, 7, 20, 7), "B": (24.5, 25, 14, 33, 12), "C": (1374.6, 1386, 841, 1804, 461)}
    for name, M in (("A", A), ("B", B), ("C", C)):
        taken = [m.steps_to(M, rng.normal(size=len(M))) for _ in range(200)]
        ray = [m.rayleigh_steps(M, rng.normal(size=len(M))) for _ in range(50)]
        got = (round(m.predicted(M), 1), np.median(taken), min(taken), max(taken), np.median(ray))
        assert got == pytest.approx(expected[name], abs=1)


def test_problem_special_starts():
    m = load("budget")
    D = np.diag([5.0, 4.0, 1.0])
    assert m.predicted(D) == pytest.approx(61.9, abs=0.05)
    assert m.steps_to(D, np.array([1.0, 1.0, 1.0])) == 62
    assert m.steps_to(D, np.array([1.0, 0.0, 1.0])) == 9
    assert m.steps_to(D, np.array([1e-6, 1.0, 1.0])) == 124
    assert np.log(1e12) / np.log(1.25) == pytest.approx(123.8, abs=0.05)
    assert np.log(1e6) / np.log(5.0) == pytest.approx(8.6, abs=0.05)


def test_problem_mutant_ratio_upside_down_is_not_the_budget():
    assert np.log(1e6) / np.log(4 / 5) < 0


def test_problem_q7_rayleigh_order():
    A = np.diag([3.0, 1.0])
    for e in (1e-1, 1e-2, 1e-3):
        v = np.array([1.0, e])
        assert 3 - v @ A @ v / (v @ v) == pytest.approx(2 * e * e / (1 + e * e))


def test_problem_q13_q14():
    assert 1375 * 2e7 == pytest.approx(2.75e10)
    assert np.log(1e6) / np.log(1 / (1 - 1e-6)) == pytest.approx(1.38e7, rel=0.01)


def test_interview_300_steps():
    assert 300 * np.log10(3.618) == pytest.approx(167.5, abs=0.5)
    v = np.array([1e167, 1e167])
    with np.errstate(over="ignore"):
        assert (v / np.linalg.norm(v)).tolist() == [0.0, 0.0]
    w = v / np.abs(v).max()
    assert np.linalg.norm(w / np.linalg.norm(w)) == pytest.approx(1.0)
