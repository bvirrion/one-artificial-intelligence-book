"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
EX = CH / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth04x_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def chain():
    return load("chain")


def test_ex1():
    A, B, C = np.zeros((3, 2)), np.zeros((2, 4)), np.zeros((4, 4))
    assert (A @ B).shape == (3, 4) and (B @ C).shape == (2, 4) and (A @ B @ C).shape == (3, 4)
    for x, y in ((B, A), (C, B), (A, C)):
        with pytest.raises(ValueError):
            x @ y


def test_ex2():
    A = np.array([[1, 2], [0, 1]])
    B = np.array([[1, 0], [3, 1]])
    assert (A @ B).tolist() == [[7, 2], [3, 1]]
    assert (B @ A).tolist() == [[1, 2], [3, 7]]
    r = np.random.default_rng(0)
    M, N = r.normal(size=(2, 2)), r.normal(size=(2, 2))
    assert np.linalg.det(M @ N) == pytest.approx(np.linalg.det(M) * np.linalg.det(N))


def test_ex3():
    assert np.broadcast_shapes((3, 1), (1, 4)) == (3, 4)
    assert np.broadcast_shapes((3,), (3, 1)) == (3, 3)
    with pytest.raises(ValueError):
        np.broadcast_shapes((2, 3), (3, 3))
    assert np.broadcast_shapes((8, 1, 6, 1), (7, 1, 5)) == (8, 7, 6, 5)


def test_ex4_covariance():
    X = np.random.default_rng(0).normal(size=(50, 3))
    X = X - X.mean(axis=0)
    assert np.allclose(X.T @ X, 50 * np.cov(X.T, bias=True))


def test_ex5():
    m = load("standardise")
    assert np.allclose(m.Z.mean(axis=0), 0)
    assert np.allclose(m.Z.std(axis=0), 1)
    assert np.allclose(m.R.mean(axis=1), 0)
    with pytest.raises(ValueError):
        m.X - m.X.mean(axis=1)


def test_ex6():
    m = load("cosine_matrix")
    assert m.C[3, 7] == pytest.approx(-0.163656, abs=1e-6)
    assert m.off.std() == pytest.approx(0.14, abs=0.005)


def test_ex7(capsys):
    load("pairwise_expand")
    out = capsys.readouterr().out
    assert "81.9 MB" in out and "5.1 MB" in out and "51.2 GB and 3.2 GB" in out
    assert "with the guard, nans: 0" in out
    assert "nan entries on random data: 216 all on the diagonal: True" in out


def test_ex8_identity():
    m = load("pair_loss")
    for w in ([3.0, 0.5], [0.0, 0.5], [1.7, -0.3]):
        bug, vp, vy, gap = m.parts(np.array(w))
        assert bug == pytest.approx(vp + vy + gap)
    assert m.parts(np.array([3.0, 0.5]))[0] == pytest.approx(5.8588, abs=1e-4)
    assert m.y.var() == pytest.approx(2.9414, abs=1e-4)
    assert m.y.mean() == pytest.approx(0.4547, abs=1e-4)


def test_q2_and_q4(chain):
    assert chain.brute((10, 100, 5, 50)) == (7500, 75000, 2)
    assert [chain.brute((2,) * (k + 1))[2] for k in range(2, 8)] == [1, 2, 5, 14, 42, 132]


def test_q7_memo_equals_brute(chain):
    rng = np.random.default_rng(0)
    for _ in range(100):
        dims = tuple(int(v) for v in rng.integers(1, 30, size=int(rng.integers(3, 8))))
        assert chain.best(dims) == chain.brute(dims)[0]


def test_q8_greedy(chain):
    assert chain.greedy((25, 17, 1, 23)) == 10166
    assert chain.best((25, 17, 1, 23)) == 1000
    assert 17 * 1 * 23 == 391 and 25 * 17 * 23 == 9775 and 25 * 17 == 425 and 25 * 23 == 575


def test_greedy_mutant_is_not_the_memo(chain):
    assert chain.greedy((25, 17, 1, 23)) != chain.best((25, 17, 1, 23))


def test_q11_q12_q13(chain):
    n, k = 1000, 10
    d = (n,) * (k + 1) + (1,)
    assert chain.right_to_left(d) == 10_000_000
    assert chain.left_to_right(d) == 9_001_000_000
    assert chain.best(d) == 10_000_000
    assert chain.best((1,) + (n,) * (k + 1)) == 10_000_000
    assert chain.right_to_left((1, 1000, 2, 1)) == 3000
    assert chain.best((1, 1000, 2, 1)) == 2002


def test_q15_predicted_ratio(chain):
    n, k = 400, 6
    d = (n,) * (k + 1) + (1,)
    assert chain.left_to_right(d) / chain.right_to_left(d) == pytest.approx(333.5)


def test_q17_formula(chain):
    n, k = 1000, 10
    d = (n,) * (k + 1) + (1,)
    assert ((k - 1) * n + 1) / k == pytest.approx(chain.left_to_right(d) / chain.right_to_left(d))


def test_interviews():
    assert 3 * 10**8 == 3 * (10_000**2)
    assert (2 * 10**12 + 10**8) / (3 * 10**8) > 6000
    assert 20000**2 * 768 * 8 / 1e12 == pytest.approx(2.46, abs=0.01)
    assert 20000**2 * 8 / 1e9 == pytest.approx(3.2)
