"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth07x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1_ex2_ex3():
    assert np.allclose(np.linalg.svd(np.diag([3.0, -2.0]))[1], [3, 2])
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert np.linalg.norm(A) == pytest.approx(5)
    assert np.allclose(np.linalg.svd(A)[1], [5, 0])
    assert np.linalg.cond(2 * np.eye(2)) == pytest.approx(1)


def test_ex4_ex6():
    A = np.random.default_rng(0).normal(size=(4, 4))
    s = np.linalg.svd(A)[1]
    assert np.linalg.norm(A) ** 2 == pytest.approx((s ** 2).sum())
    assert np.linalg.cond(np.linalg.inv(A)) == pytest.approx(np.linalg.cond(A))
    assert np.linalg.cond(A.T @ A) == pytest.approx(np.linalg.cond(A) ** 2, rel=1e-6)


def test_ex5():
    assert 50 * (2000 + 500 + 1) == 125050
    assert 10 ** 6 / 2501 == pytest.approx(400, abs=1)


def test_ex7(capsys):
    load("pinv_shortest")
    out = capsys.readouterr().out
    assert "t = 0.0: residual 0.376524, length 0.756890" in out
    assert "t = 0.5: residual 0.376524, length 0.907129" in out
    assert "t = -2.0: residual 0.376524, length 2.138430" in out


@pytest.mark.reference
def test_ex8(capsys):
    load("word_vectors")
    out = capsys.readouterr().out
    assert "share of squares kept at k = 50: 0.937" in out
    assert "k50 ['air', 'liquid', 'sunlight', 'rising', 'apple']" in out
    assert "k50 ['acids', 'ligand', 'chain', 'fatty', 'amino']" in out


@pytest.mark.parametrize("n,cond,digits", [(2, 19.3, 15.18), (6, 1.5e7, 9.62), (10, 1.6e13, 3.77), (12, 1.75e16, 0.16)])
def test_problem_table(n, cond, digits):
    m = load("hilbert_digits")
    assert np.linalg.cond(m.hilbert(n)) == pytest.approx(cond, rel=0.02)
    assert m.digits(n) == pytest.approx(digits, abs=0.3)


def test_problem_exact_cond():
    m = load("hilbert_digits")
    assert m.exact_cond_1(2) == pytest.approx(27)
    assert m.exact_cond_1(12) == pytest.approx(4.12e16, rel=0.01)
    assert m.exact_cond_1(16) == pytest.approx(5.06e22, rel=0.01)


def test_q8_det():
    m = load("hilbert_digits")
    assert np.linalg.det(m.hilbert(6)) == pytest.approx(5.4e-18, rel=0.02)
    assert m.digits(6) > 9


def test_problem_growth():
    m = load("hilbert_digits")
    n = np.arange(2, 13)
    slope = np.polyfit(n, np.log10([np.linalg.cond(m.hilbert(int(k))) for k in n]), 1)[0]
    assert slope == pytest.approx(1.499, abs=0.01)


def test_q15_small_residual_wrong_x():
    m = load("hilbert_digits")
    A = m.hilbert(12)
    x = np.linalg.solve(A, A @ np.ones(12))
    assert np.abs(A @ x - A @ np.ones(12)).max() < 1e-15
    assert np.abs(x - 1).max() > 0.5


def test_interview_memory():
    assert (10 ** 6) ** 2 * 8 / 1e12 == 8
