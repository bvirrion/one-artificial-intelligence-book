"""Every number printed in the answers to Book 20, chapter 2 (Linear Algebra)."""

import math
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

NONNUMERIC = {}


def rng(seed=0):
    return np.random.default_rng(seed)


def test_q1():
    params = 512 * 2048 + 2048
    assert params == 1_050_624
    macs = 32 * 128 * 512 * 2048
    assert macs == 4_294_967_296
    assert round(macs / 1e9, 1) == 4.3
    assert round(32 * 128 * 2048 / 1e6, 1) == 8.4
    # second route: a real layer, counted
    x = np.ones((4096, 512), dtype=np.float32)
    w = np.ones((512, 2048), dtype=np.float32)
    assert (x @ w)[0, 0] == 512  # each output is a length-512 dot product
    assert round(2 * macs / 1e9, 1) == 8.6


def test_q2():
    a, v, w = np.ones((3, 4)), np.arange(4.0), np.arange(3.0)
    assert (a @ v).shape == (3,)
    assert (w @ a).shape == (4,)
    assert np.outer(w, v).shape == (3, 4)
    assert np.array_equal(a * v, np.tile(v, (3, 1)))
    with pytest.raises(ValueError):
        _ = a * w
    assert np.array_equal(a * w[:, None], np.tile(w[:, None], (1, 4)))


def test_q3():
    r = rng(1)
    a, b = r.standard_normal((5, 3)), r.standard_normal((3, 5))
    assert np.linalg.matrix_rank(a @ b) == 3
    assert np.linalg.matrix_rank(b @ a) == 3
    assert math.isclose(np.trace(a @ b), np.trace(b @ a), rel_tol=1e-12)
    big = np.sort_complex(np.linalg.eigvals(a @ b))
    small = np.linalg.eigvals(b @ a)
    nonzero = big[np.abs(big) > 1e-9]
    assert len(nonzero) == 3
    assert np.allclose(np.sort_complex(nonzero), np.sort_complex(small))


def test_q4():
    r = rng(2)
    u, v, x = r.standard_normal(1000), r.standard_normal(1000), r.standard_normal(1000)
    m = np.outer(u, v)
    assert np.linalg.matrix_rank(m) == 1
    assert np.allclose(m @ x, u * (v @ x))
    assert 1000 * 1000 / (1000 + 1000) == 500


def test_q5():
    r = rng(3)
    a = r.standard_normal((3, 5))
    assert np.linalg.matrix_rank(a) == 3
    assert 5 - np.linalg.matrix_rank(a) == 2
    b = r.standard_normal(3)
    x0 = np.linalg.pinv(a) @ b
    assert np.allclose(a @ x0, b)
    _, _, vt = np.linalg.svd(a)
    null = vt[3:]
    assert np.allclose(a @ (x0 + null.T @ np.array([2.0, -7.0])), b)


def test_q6():
    n = np.array([1.0, 2.0, 2.0]) / 3
    p = np.eye(3) - np.outer(n, n)
    assert np.allclose(np.sort(np.linalg.eigvalsh(p)), [0, 1, 1])
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    ev = np.linalg.eigvals(rot)
    assert np.allclose(np.sort(ev.imag), [-1, 1]) and np.allclose(ev.real, 0)
    assert math.isclose(np.linalg.det(rot), 1) and math.isclose(np.trace(rot), 0, abs_tol=1e-15)
    t = np.array([[2.0, 5, 1], [0, -1, 3], [0, 0, 7]])
    assert np.allclose(np.sort(np.linalg.eigvals(t).real), [-1, 2, 7])
    refl = np.eye(3) - 2 * np.outer(n, n)
    assert np.allclose(np.sort(np.linalg.eigvalsh(refl)), [-1, 1, 1])


def test_q7():
    q, _ = np.linalg.qr(rng(4).standard_normal((4, 4)))
    a = q @ np.diag([1.0, 2, 3, 4]) @ q.T
    assert math.isclose(np.linalg.det(a), 24)
    assert math.isclose(np.trace(a), 10)
    assert np.allclose(np.linalg.eigvalsh(a @ a), [1, 4, 9, 16])
    assert np.allclose(np.sort(np.linalg.eigvalsh(np.linalg.inv(a))), [1 / 4, 1 / 3, 1 / 2, 1])
    assert math.isclose(np.linalg.det(a + 3 * np.eye(4)), 840)
    assert F(1) * F(1, 2) * F(1, 3) * F(1, 4) == F(1, 24)


def test_q8():
    s = np.array([10.0, 5, 2, 1])
    u, _ = np.linalg.qr(rng(5).standard_normal((6, 4)))
    v, _ = np.linalg.qr(rng(6).standard_normal((4, 4)))
    a = u @ np.diag(s) @ v.T
    uu, ss, vt = np.linalg.svd(a)
    a2 = uu[:, :2] @ np.diag(ss[:2]) @ vt[:2]
    assert math.isclose(np.linalg.norm(a - a2), math.sqrt(5))
    assert round(math.sqrt(5), 3) == 2.236
    assert math.isclose(np.linalg.norm(a - a2, 2), 2)
    assert round(125 / 130 * 100, 1) == 96.2
    assert round(2 * 2000 / 1e6 * 100, 1) == 0.4


def test_q9():
    q, _ = np.linalg.qr(rng(7).standard_normal((3, 3)))
    assert np.allclose(np.linalg.svd(q, compute_uv=False), 1)
    m = np.outer([3.0, 4.0], [1.0, 0.0, 0.0])
    assert np.allclose(np.linalg.svd(m, compute_uv=False), [5, 0])
    a = np.diag([2.0, 1.0])
    assert np.allclose(np.linalg.svd(-3 * a, compute_uv=False), [6, 3])


def test_q10():
    n, d = 10**5, 512
    assert d * d == 262_144
    assert d * d * 4 == 2**20  # 1 MB
    assert round(n * d * d / 1e10, 2) == 2.62
    assert n * n * 4 == 40 * 10**9
    assert n * n * d == 5.12e12
    assert round(n**3 / 3 / 1e14, 1) == 3.3
    x = rng(8).standard_normal((300, 20))
    assert np.linalg.matrix_rank(x @ x.T) == 20


def test_q11():
    x = rng(9).standard_normal((100, 20)) + 5
    with pytest.raises(ValueError):
        _ = x - x.mean(axis=1)
    sq = rng(10).standard_normal((20, 20)) + 5
    wrong = sq - sq.mean(axis=1)
    assert not np.allclose(wrong.mean(axis=0), 0)  # runs, and is wrong
    assert math.isclose(wrong[3, 7], sq[3, 7] - sq[7].mean())
    right = x - x.mean(axis=0, keepdims=True)
    assert x.mean(axis=0, keepdims=True).shape == (1, 20)
    assert np.allclose(right.mean(axis=0), 0)


def test_q12():
    assert 4096 * 8 == 32_768
    assert 2 * 4096 * 8 == 65_536
    assert 4096**2 == 16_777_216
    assert F(65_536, 16_777_216) == F(1, 256)
    assert round(65_536 / 16_777_216 * 100, 2) == 0.39
    r = rng(11)
    w = r.standard_normal((64, 64))
    b, a = r.standard_normal((64, 8)), r.standard_normal((8, 64))
    assert np.linalg.matrix_rank(b @ a) == 8
    assert np.linalg.matrix_rank(w + b @ a) == 64
    # the lower bound is reachable: an update can remove 8 directions
    u, s, vt = np.linalg.svd(w)
    cut = -(u[:, :8] * s[:8]) @ vt[:8]
    assert np.linalg.matrix_rank(w + cut) == 56


def test_q13():
    a = np.array([[1.0, 2.0, 2.0]])
    x = np.linalg.lstsq(a, np.array([9.0]), rcond=None)[0]
    assert np.allclose(x, [1, 2, 2])
    assert math.isclose(np.linalg.norm(x), 3)
    assert np.allclose(np.linalg.pinv(a) @ [9.0], x)
    assert np.linalg.norm([9.0, 0, 0]) == 9
    # gradient descent from zero ends at the minimum-norm solution
    z = np.zeros(3)
    for _ in range(500):
        z -= 0.05 * a.T @ (a @ z - 9)
    assert np.allclose(z, [1, 2, 2])


def test_q14():
    r = rng(12)
    cat = r.integers(0, 4, 1000)
    x = np.c_[np.ones(1000), np.eye(4)[cat]]
    assert np.linalg.matrix_rank(x) == 4
    y = np.array([1.0, 3, -2, 0.5])[cat] + r.standard_normal(1000)
    b1 = np.linalg.lstsq(x, y, rcond=None)[0]
    b2 = b1 + 1.7 * np.array([1, -1, -1, -1, -1])
    assert np.allclose(x @ b1, x @ b2)
    # dropping the intercept gives the category means
    b3 = np.linalg.lstsq(x[:, 1:], y, rcond=None)[0]
    assert np.allclose(b3, [y[cat == k].mean() for k in range(4)])


def test_q15():
    x = rng(13).standard_normal((100, 5))
    h = x @ np.linalg.solve(x.T @ x, x.T)
    ev = np.sort(np.linalg.eigvalsh(h))
    assert np.allclose(ev[-5:], 1) and np.allclose(ev[:95], 0, atol=1e-10)
    assert math.isclose(np.trace(h), 5)
    assert math.isclose(np.diag(h).mean(), 0.05)
    # expected RSS = 95 sigma^2, by simulation
    r = rng(14)
    rss = [np.sum(((np.eye(100) - h) @ r.standard_normal(100)) ** 2) for _ in range(4000)]
    assert abs(np.mean(rss) - 95) < 1.0


def test_q16():
    a = np.array([[5.0, 2.0], [2.0, 2.0]])
    ev, vec = np.linalg.eigh(a)
    assert np.allclose(ev, [1, 6])
    assert np.allclose(np.abs(vec[:, 1]), np.array([2, 1]) / math.sqrt(5))
    assert np.allclose(np.abs(vec[:, 0]), np.array([1, 2]) / math.sqrt(5))
    assert round(6 / math.log10(6), 1) == 7.7 and math.ceil(6 / math.log10(6)) == 8
    # run it: start error 1 along e2
    e1, e2 = np.array([2, 1]) / math.sqrt(5), np.array([1, -2]) / math.sqrt(5)
    x = e1 + e2
    for _ in range(8):
        x = a @ x
    assert abs(x @ e2) / abs(x @ e1) < 1e-6
    x = e1 + e2
    for _ in range(7):
        x = a @ x
    assert abs(x @ e2) / abs(x @ e1) > 1e-6  # 7 steps are not enough
    assert round(math.log(1e6) / math.log(6 / 5.8), -2) == 400
    assert math.ceil(6 / math.log10(36)) == 4


def test_q17():
    c = np.array([[4.0, 2.0], [2.0, 3.0]])
    assert np.array([1, -1]) @ c @ np.array([1, -1]) == 3
    ev = np.linalg.eigvalsh(c)
    assert np.allclose(ev, [(7 - math.sqrt(17)) / 2, (7 + math.sqrt(17)) / 2])
    assert [round(e, 3) for e in ev] == [1.438, 5.562]
    assert round(ev[1] / 7 * 100, 1) == 79.5
    rho = 2 / math.sqrt(12)
    assert round(rho, 3) == 0.577
    assert round(1 + rho, 3) == 1.577 and round(1 - rho, 3) == 0.423
    assert round((1 + rho) / 2 * 100, 1) == 78.9


def test_q18():
    a = np.diag([5.0, -5.0])
    x = np.array([1.0, 1.0]) / math.sqrt(2)
    seen = []
    for _ in range(6):
        y = a @ x
        seen.append((x @ a @ x / (x @ x), np.linalg.norm(y) / np.linalg.norm(x)))
        x = y / np.linalg.norm(y)
    assert all(abs(rq) < 1e-12 and math.isclose(nr, 5) for rq, nr in seen)
    assert np.allclose(np.abs(x), 1 / math.sqrt(2))  # still not an axis
    b = a + np.eye(2)
    x = np.array([1.0, 1.0])
    for _ in range(80):
        x = b @ x
        x /= np.linalg.norm(x)
    assert np.allclose(x, [1, 0]) and math.isclose(x @ a @ x, 5)


def test_q19():
    assert 50_000 * 768 == 38_400_000
    assert 128 * (50_000 + 768) == 6_498_304
    assert round(6_498_304 / 38_400_000 * 100, 1) == 16.9
    k = 38_400_000 / 50_768
    assert round(k, 1) == 756.4
    assert 756 * 50_768 < 38_400_000 < 757 * 50_768
    assert 128 * 768 == 98_304


def test_q20():
    s = np.array([30.0, 20, 10, 5, 5])
    var = s**2 / 100
    assert np.allclose(var, [9, 4, 1, 0.25, 0.25])
    assert var.sum() == 14.5
    assert round(13 / 14.5 * 100, 1) == 89.7
    assert round(50 / 70 * 100) == 71
    # second route: build such a matrix and run PCA through the covariance
    r = rng(15)
    u, _ = np.linalg.qr(r.standard_normal((101, 101)))
    u = u[:, 1:6]  # orthogonal to the first column ...
    one = np.ones(101) / math.sqrt(101)
    u = u - np.outer(one, one @ u)
    u, _ = np.linalg.qr(u)  # ... and to the constant vector, so centred
    v, _ = np.linalg.qr(r.standard_normal((5, 5)))
    x = u @ np.diag(s) @ v.T
    assert np.allclose(x.mean(axis=0), 0)
    assert np.allclose(np.sort(np.linalg.eigvalsh(np.cov(x.T)))[::-1], var)


def test_q21():
    assert 1000 / 0.001 == pytest.approx(1e6)
    assert (1000 + 1) / (0.001 + 1) == pytest.approx(1000)
    assert round(1000 / 1001, 3) == 0.999
    assert round(0.001 / 1.001, 6) == 0.000999
    q, _ = np.linalg.qr(rng(16).standard_normal((2, 2)))
    g = q @ np.diag([1000.0, 0.001]) @ q.T
    assert np.linalg.cond(g) == pytest.approx(1e6, rel=1e-6)
    assert np.linalg.cond(g + np.eye(2)) == pytest.approx(1000, rel=1e-9)
    b = rng(17).standard_normal(2)
    ols, ridge = np.linalg.solve(g, b), np.linalg.solve(g + np.eye(2), b)
    assert np.allclose(q.T @ ridge, (q.T @ ols) * np.array([1000 / 1001, 0.001 / 1.001]))


def test_q22():
    r = rng(18)
    d = 256
    g, x = r.standard_normal((32, d)), r.standard_normal((32, d))
    assert np.linalg.matrix_rank(np.outer(g[0], x[0])) == 1
    assert np.linalg.matrix_rank(g.T @ x / 32) == 32
    assert math.isclose(np.linalg.norm(np.outer(g[0], x[0])), np.linalg.norm(g[0]) * np.linalg.norm(x[0]))
    assert math.floor(4096**2 / 1e5) / 10 == 16.7  # 16.7 million
    # Adam's first step is sign(m), still rank 1; with second moments from other steps it is full rank
    m = np.outer(g[0], x[0])
    assert np.linalg.matrix_rank(np.sign(m)) == 1
    v = sum(np.outer(g[i], x[i]) ** 2 for i in range(32)) / 32
    assert np.linalg.matrix_rank(m / (np.sqrt(v) + 1e-8)) == d


def test_q23():
    n, p = 100, 50
    assert F(p, n - 1) == F(50, 99) and round(50 / 99, 3) == 0.505
    r2 = F(50, 99)
    assert 1 - (1 - r2) * F(n - 1, n - p - 1) == 0
    r = rng(0)
    vals = []
    for _ in range(2000):
        x = np.c_[np.ones(n), r.standard_normal((n, p))]
        y = r.standard_normal(n)
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        res = y - x @ b
        vals.append(1 - res @ res / np.sum((y - y.mean()) ** 2))
    assert round(float(np.mean(vals)), 3) == 0.504
    # 99 features fit 100 points exactly
    x = np.c_[np.ones(n), r.standard_normal((n, 99))]
    y = r.standard_normal(n)
    res = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert res @ res < 1e-15


def test_q24():
    r = rng(19)
    u, _ = np.linalg.qr(r.standard_normal((5, 3)))
    v, _ = np.linalg.qr(r.standard_normal((3, 3)))
    s = np.array([10.0, 1.0, 0.001])
    x = u @ np.diag(s) @ v.T
    noise = 0.01 * u[:, 2]
    err = np.linalg.pinv(x) @ noise
    assert math.isclose(np.linalg.norm(err), 10, rel_tol=1e-9)
    assert np.allclose(np.abs(err @ v[:, 2]), 10)
    assert math.isclose(np.linalg.norm(np.linalg.pinv(x) @ (0.01 * u[:, 0])), 0.001)
    assert math.isclose(np.linalg.norm(np.linalg.pinv(x) @ (0.01 * u[:, 1])), 0.01)
    assert np.linalg.cond(x) == pytest.approx(1e4)
    trunc = v[:, :2] @ np.diag(1 / s[:2]) @ u[:, :2].T
    assert np.linalg.norm(trunc @ noise) < 1e-12


def test_q25():
    from iv_numerics import sum_running_float32

    r = rng(0)
    a = r.random(10**6, dtype=np.float32)
    b = r.random(10**6, dtype=np.float32)
    prod = a * b
    exact = math.fsum(prod.astype(np.float64))
    assert round(exact, -3) == 250_000
    run = sum_running_float32(prod)
    rel = (run - exact) / exact
    assert round(abs(rel), 5) == 1.6e-4 and rel < 0
    assert 2**17 == 131_072 and 2.0**-6 == pytest.approx(0.0156, abs=1e-4)
    t = 2.0**-7
    assert round(t * (1 - math.log(t)), 3) == 0.046  # share of products lost
    assert round(1e6 * 2**-24, 2) == 0.06
    assert round(20 * 2**-24, 7) == pytest.approx(1.2e-6, abs=1e-7)
    assert round(math.log2(1e6)) == 20
    assert abs(float(np.sum(prod.astype(np.float64))) - exact) / exact < 1e-12  # float64 fix


@pytest.mark.reference
def test_q25_numpy_sum():
    r = rng(0)
    a = r.random(10**6, dtype=np.float32)
    b = r.random(10**6, dtype=np.float32)
    prod = a * b
    exact = math.fsum(prod.astype(np.float64))
    rel = (float(prod.sum()) - exact) / exact
    assert round(abs(rel), 8) == 2.4e-7


def test_q25_kahan():
    from iv_numerics import sum_kahan_float32

    r = rng(0)
    prod = r.random(10**5, dtype=np.float32) * r.random(10**5, dtype=np.float32)
    exact = math.fsum(prod.astype(np.float64))
    assert abs(sum_kahan_float32(prod) - exact) / exact < 1e-7


def test_q26():
    for eps in (1e-8, 1e-6):
        a = np.array([[1.0, 1e4], [eps, 1.0]])
        ev = np.sort(np.linalg.eigvals(a).real)
        assert np.allclose(ev, [1 - math.sqrt(1e4 * eps), 1 + math.sqrt(1e4 * eps)])
    assert math.isclose(1 + math.sqrt(1e4 * 1e-8), 1.01)
    assert math.isclose(math.sqrt(1e4 * 1e-12), 1e-4)
    # Weyl for a symmetric matrix and a symmetric perturbation of norm 1e-8
    s = np.array([[1.0, 2.0], [2.0, 1.0]])
    e = 1e-8 * np.array([[0.0, 1.0], [1.0, 0.0]])
    moved = np.abs(np.linalg.eigvalsh(s + e) - np.linalg.eigvalsh(s))
    assert moved.max() <= 1e-8 * (1 + 1e-6)


def test_q27():
    a = np.array([[3.0, 0.0], [4.0, 5.0]])
    u, s, vt = np.linalg.svd(a)
    assert np.allclose(s, [math.sqrt(45), math.sqrt(5)])
    assert [round(x, 3) for x in s] == [6.708, 2.236]
    assert np.allclose(np.linalg.eigvalsh(a.T @ a), [5, 45])
    assert np.allclose(np.abs(vt[0]), [1 / math.sqrt(2)] * 2)
    assert np.allclose(np.abs(u[:, 0]), np.array([1, 3]) / math.sqrt(10))
    assert [round(x, 3) for x in np.abs(u[:, 0])] == [0.316, 0.949]
    a1 = s[0] * np.outer(u[:, 0], vt[0])
    assert np.allclose(a1, [[1.5, 1.5], [4.5, 4.5]])
    assert math.isclose(3 * math.sqrt(5) / math.sqrt(20), 1.5)
    assert math.isclose(np.linalg.norm(a - a1), math.sqrt(5))
    assert math.isclose(s[0] * s[1], 15) and math.isclose(np.sum(a**2), 50)
    assert np.allclose(np.sort(np.linalg.eigvals(a)), [3, 5])


def test_q28():
    d = 1000
    logp = -d / 2 * math.log(2 * math.pi * 0.25)
    assert math.isclose(logp, -500 * math.log(math.pi / 2))
    assert round(logp, 2) == -225.79
    assert round(logp / math.log(10), 2) == -98.06
    dens = math.exp(logp)
    assert dens > np.finfo(float).tiny and f"{dens:.1e}" == "8.7e-99"
    assert f"{np.finfo(float).tiny:.1e}" == "2.2e-308"
    cov = 0.25 * np.eye(d)
    assert np.linalg.det(cov) == 0.0
    with np.errstate(over="ignore"):
        assert np.linalg.det(4 * np.eye(d)) == math.inf
    assert round(d * math.log10(0.25), 2) == -602.06
    sign, logdet = np.linalg.slogdet(cov)
    assert sign == 1 and math.isclose(logdet, d * math.log(0.25))
    chol = np.linalg.cholesky(cov)
    assert math.isclose(2 * np.sum(np.log(np.diag(chol))), logdet)
    assert math.isclose(-d / 2 * math.log(2 * math.pi) - logdet / 2, logp)
    assert 5e-324 > 0 and 5e-324 / 2 == 0
    # a typical sample: x' S^-1 x near d
    x = rng(22).standard_normal(d) * 0.5
    assert abs(x @ x / 0.25 - d) < 3 * math.sqrt(2 * d)
    typ = logp - d / 2
    assert round(typ, 1) == -725.8 and round(typ / math.log(10), 1) == -315.2
    assert 0 < math.exp(typ) < np.finfo(float).tiny and math.exp(typ) ** 2 == 0


def test_q29():
    n, rho = 10, 0.9
    c = (1 - rho) * np.eye(n) + rho * np.ones((n, n))
    ev = np.sort(np.linalg.eigvalsh(c))
    assert np.allclose(ev[:-1], 1 - rho) and math.isclose(ev[-1], 1 + (n - 1) * rho)
    assert math.isclose(np.linalg.cond(c), 91)
    lo = -1 / 9
    assert round(lo, 3) == -0.111
    edge = (1 - lo) * np.eye(n) + lo * np.ones((n, n))
    assert abs(np.linalg.eigvalsh(edge)[0]) < 1e-12
    w = np.ones(n) / n
    assert math.isclose(w @ c @ w, rho + (1 - rho) / n) and math.isclose(w @ c @ w, 0.91)
    # simulation of the average's variance
    r = rng(20)
    z = r.multivariate_normal(np.zeros(n), c, size=200_000).mean(axis=1)
    assert abs(z.var() - 0.91) < 0.01


def test_q30():
    r = rng(21)
    n, d, lam = 30, 400, 0.7
    x, y = r.standard_normal((n, d)), r.standard_normal(n)
    primal = np.linalg.solve(x.T @ x + lam * np.eye(d), x.T @ y)
    dual = x.T @ np.linalg.solve(x @ x.T + lam * np.eye(n), y)
    assert np.allclose(primal, dual)
    n, d = 100, 10_000
    assert n * d * d == 10**10
    assert round(d**3 / 3 / 1e11, 1) == 3.3
    assert n * n * d == 10**8 and round(n**3 / 3 / 1e5, 1) == 3.3 and n * d == 10**6
    # Woodbury: a rank-k update of a known inverse
    m, k = 50, 3
    a = r.standard_normal((m, m)) + m * np.eye(m)
    ainv = np.linalg.inv(a)
    u, c, v = r.standard_normal((m, k)), np.eye(k), r.standard_normal((k, m))
    wood = ainv - ainv @ u @ np.linalg.inv(np.linalg.inv(c) + v @ ainv @ u) @ v @ ainv
    assert np.allclose(wood, np.linalg.inv(a + u @ c @ v))
