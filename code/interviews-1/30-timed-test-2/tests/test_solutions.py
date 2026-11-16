"""Every number printed in the answers to Book 20, chapter 30 (Timed Test 2): the broken stick, the hiring problem,
a discriminant helped by a feature without signal, conjugate gradients by hand, random projections, two graph
Laplacians, kernel checks, an attack on a linear model, Lipschitz bounds, magnitude pruning, a triplet loss, the
capacity of a linear readout, scalar linear-quadratic control, random termination against discounting, and the
collapse of the cross-entropy method on a linear objective."""

import math

import numpy as np
from scipy import optimize, stats

NONNUMERIC = {}


def test_q1():
    rng = np.random.default_rng(0)
    u = np.sort(rng.random((1_000_000, 2)), axis=1)
    pieces = np.stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]], axis=1)
    longest = pieces.max(axis=1)
    assert round((longest < 0.5).mean(), 4) == 0.2497 and round(longest.mean(), 4) == 0.6113
    exact = 1 / 3 + 8 / 27 - 1 / 54
    assert abs(exact - 11 / 18) < 1e-15 and round(11 / 18, 3) == 0.611


def hire(n, r):
    return 1 / n if r == 1 else (r - 1) / n * sum(1 / (i - 1) for i in range(r, n + 1))


def test_q2():
    p = {r: hire(10, r) for r in range(1, 11)}
    assert max(p, key=p.get) == 4 and round(p[4], 3) == 0.399
    assert [round(p[r], 3) for r in (3, 4, 5, 6)] == [0.366, 0.399, 0.398, 0.373]
    rng = np.random.default_rng(1)
    wins = 0
    for _ in range(100_000):
        order = rng.permutation(10)
        bar = order[:3].max()
        later = [x for x in order[3:] if x > bar]
        wins += bool(later) and later[0] == 9
    assert abs(wins / 100_000 - p[4]) < 0.005
    big = max(hire(1000, r) for r in range(300, 420))
    assert abs(big - 1 / math.e) < 0.001 and round(1 / math.e, 3) == 0.368


def test_q3():
    cov = np.array([[1, 0.5], [0.5, 1]])
    mu = np.array([2.0, 0.0])
    delta = math.sqrt(mu @ np.linalg.solve(cov, mu))
    assert round(stats.norm.cdf(-1), 3) == 0.159 and round(delta, 3) == 2.309 and round(delta / 2, 3) == 1.155
    assert round(stats.norm.cdf(-delta / 2), 3) == 0.124 and round(delta**2, 2) == 5.33
    direction = np.linalg.solve(cov, mu)
    assert [round(v, 2) for v in direction] == [2.67, -1.33]
    v = np.array([1, -0.5])
    assert round(v @ cov @ v, 6) == 0.75 and round(2 / math.sqrt(0.75), 3) == 2.309


def test_q4():
    a = np.array([[4, 1], [1, 3.0]])
    b = np.array([1, 2.0])
    x, r = np.zeros(2), b.copy()
    p = r.copy()
    path = []
    for _ in range(2):
        ap = a @ p
        alpha = (r @ r) / (p @ ap)
        x = x + alpha * p
        r_new = r - alpha * ap
        beta = (r_new @ r_new) / (r @ r)
        path.append((alpha, x.copy(), r_new.copy(), beta))
        p, r = r_new + beta * p, r_new
    assert path[0][0] == 0.25 and list(path[0][1]) == [0.25, 0.5] and list(path[0][2]) == [-0.5, 0.25]
    assert path[0][3] == 0.0625 and round(path[1][0], 3) == 0.364
    assert np.allclose(x, [1 / 11, 7 / 11]) and np.allclose(a @ x, b)
    ev = np.linalg.eigvalsh(a)
    assert np.allclose(ev, [(7 - math.sqrt(5)) / 2, (7 + math.sqrt(5)) / 2]) and [round(e, 3) for e in ev] == [2.382, 4.618]
    kappa = ev[1] / ev[0]
    q = (kappa - 1) / (kappa + 1)
    assert round(kappa, 2) == 1.94 and round(q, 3) == 0.319 and round(math.log(1e-6) / math.log(q), 1) == 12.1
    xs, steps = np.zeros(2), 0
    sol = np.linalg.solve(a, b)
    while np.linalg.norm(xs - sol) > 1e-6 * np.linalg.norm(sol):
        xs = xs - 2 / 7 * (a @ xs - b)
        steps += 1
    assert steps <= 13


def test_q5():
    for k, sd in ((20, 0.316), (200, 0.1)):
        assert round(math.sqrt(2 / k), 3) == sd
    off = stats.chi2.cdf(0.7 * 20, 20) + stats.chi2.sf(1.3 * 20, 20)
    assert round(off, 3) == 0.335
    rng = np.random.default_rng(2)
    x = rng.standard_normal(50)
    ratios = [np.sum((rng.normal(0, math.sqrt(1 / 20), (20, 50)) @ x) ** 2) / (x @ x) for _ in range(20_000)]
    assert abs(np.mean(ratios) - 1) < 0.01 and abs(np.std(ratios) - math.sqrt(0.1)) < 0.01
    pairs = 1000 * 999 / 2
    assert pairs == 499_500 and 0.1 / pairs < 2.01e-7
    k = next(k for k in range(100, 3000, 10) if (stats.chi2.cdf(0.8 * k, k) + stats.chi2.sf(1.2 * k, k)) * pairs < 0.1)
    assert k == 1450


def laplacian(n, edges):
    lap = np.zeros((n, n))
    for i, j in edges:
        lap[i, j] = lap[j, i] = -1
    np.fill_diagonal(lap, -lap.sum(axis=1))
    return lap


def test_q6():
    lap = laplacian(6, [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)])
    w, v = np.linalg.eigh(lap)
    assert round(w[1], 3) == 0.438 and abs(w[1] - (5 - math.sqrt(17)) / 2) < 1e-12
    f = v[:, 1] * np.sign(v[0, 1])
    assert all(f[:3] > 0) and all(f[3:] < 0) and round(f[2] / f[0], 3) == 0.562
    path = laplacian(4, [(0, 1), (1, 2), (2, 3)])
    w, v = np.linalg.eigh(path)
    assert np.allclose(w, [2 - 2 * math.cos(k * math.pi / 4) for k in range(4)]) and round(w[1], 3) == 0.586
    g = np.array([1, math.sqrt(2) - 1, 1 - math.sqrt(2), -1])
    assert np.allclose(path @ g, (2 - math.sqrt(2)) * g) and round(w[3], 3) == 3.414


def test_q7():
    rng = np.random.default_rng(3)
    pts = rng.uniform(0.1, 5, 30)
    for k in (np.minimum, lambda x, y: np.cos(x - y), lambda x, y: np.exp(x * y / 10)):
        gram = k(pts[:, None], pts[None, :])
        assert np.linalg.eigvalsh(gram).min() > -1e-9
    assert round(np.linalg.det(np.array([[1, 2], [2, 2.0]])), 6) == -2
    assert 0 * 0 - 1 == -1


def test_q8():
    d, eps = 10_000, 0.01
    rng = np.random.default_rng(4)
    w = 0.01 * rng.choice([-1.0, 1.0], d)
    attack = eps * np.sign(w)
    assert round(attack @ w, 9) == 1.0 and round(np.linalg.norm(w), 9) == 1.0
    changes = [(eps * rng.choice([-1.0, 1.0], d)) @ w for _ in range(2000)]
    assert abs(np.std(changes) - 0.01) < 0.001 and abs(np.mean(changes)) < 0.001
    assert round(np.linalg.norm(attack), 9) == 1.0 and math.sqrt(d) == 100


def test_q9():
    x = np.linspace(-3, 3, 601)
    w1a, w1b, w2 = np.array([1.0, -1.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0])
    fa = np.maximum(np.outer(x, w1a), 0) @ w2
    fb = np.maximum(np.outer(x, w1b), 0) @ w2
    assert np.allclose(fa, abs(x)) and round(np.linalg.norm(w1a) * np.linalg.norm(w2), 9) == 2
    assert round(np.abs(np.diff(fa) / np.diff(x)).max(), 9) == 1 and round(np.abs(np.diff(fb) / np.diff(x)).max(), 9) == 2
    assert round(1.5**10, 1) == 57.7


def kept_share(fraction):
    c = stats.norm.ppf(1 - fraction / 2)
    return c, 2 * (c * stats.norm.pdf(c) + fraction / 2)


def test_q10():
    c10, s10 = kept_share(0.1)
    c50, s50 = kept_share(0.5)
    assert round(c10, 3) == 1.645 and round(stats.norm.pdf(c10), 3) == 0.103 and round(s10, 3) == 0.439
    assert round(c50, 3) == 0.674 and round(stats.norm.pdf(c50), 3) == 0.318 and round(s50, 3) == 0.929
    assert round(math.sqrt(1 - s10), 2) == 0.75 and round(math.sqrt(1 - s50), 2) == 0.27 and round(math.sqrt(0.5), 2) == 0.71
    rng = np.random.default_rng(5)
    w = rng.standard_normal(1_000_000)
    top = np.sort(w**2)[::-1]
    assert abs(top[:100_000].sum() / top.sum() - s10) < 0.002 and abs(top[:500_000].sum() / top.sum() - s50) < 0.002


def test_q11():
    losses = [max(0.0, 0.8 - dn + 0.5) for dn in (0.6, 1.0, 1.5)]
    assert [round(v, 6) for v in losses] == [0.7, 0.3, 0.0]
    a, p, n = np.zeros(2), np.array([0.8, 0]), np.array([0, 1.0])

    def loss(a):
        return max(0.0, np.linalg.norm(a - p) - np.linalg.norm(a - n) + 0.5)

    assert round(loss(a), 6) == 0.3
    h = 1e-6
    grad = [(loss(a + h * e) - loss(a - h * e)) / (2 * h) for e in np.eye(2)]
    assert np.allclose(grad, [-1, 1], atol=1e-6)


def cover(n, d):
    return 2 ** (1 - n) * sum(math.comb(n - 1, k) for k in range(d))


def separable(x, y):
    res = optimize.linprog(np.zeros(x.shape[1]), A_ub=-(y[:, None] * x), b_ub=-np.ones(len(y)), bounds=(None, None))
    return res.status == 0


def test_q12():
    assert [round(cover(n, 10), 3) for n in (10, 15, 20, 25, 30)] == [1.0, 0.910, 0.5, 0.154, 0.031]
    rng = np.random.default_rng(6)
    for n in (15, 20, 25):
        hits = sum(separable(rng.standard_normal((n, 10)), rng.choice([-1.0, 1.0], n)) for _ in range(400))
        assert abs(hits / 400 - cover(n, 10)) < 0.06
    assert 2 * 512 == 1024


def test_q13():
    phi = (1 + math.sqrt(5)) / 2
    assert abs(phi**2 - phi - 1) < 1e-12 and abs(1 + phi / (1 + phi) - phi) < 1e-12
    k = phi / (1 + phi)
    assert round(k, 3) == 0.618 and abs(k - 1 / phi) < 1e-12 and round(1 - k, 3) == 0.382

    def cost(k, x=1.0, steps=200):
        total = 0.0
        for _ in range(steps):
            u = -k * x
            total += x * x + u * u
            x = x + u
        return total

    assert round(cost(k), 3) == 1.618 and round(cost(0.5), 3) == 1.667 and round(cost(0.5) / cost(k) - 1, 2) == 0.03
    assert cost(0.0, steps=50) == 50


def test_q14():
    p = 0.1
    assert round(1 / p, 6) == 10 and round((1 - p) / p**2, 6) == 90 and round(math.sqrt(90), 2) == 9.49
    assert round(0.9**20, 3) == 0.122
    rng = np.random.default_rng(7)
    lengths = rng.geometric(p, 200_000)
    assert abs(lengths.mean() - 10) < 0.1 and abs(lengths.std() - math.sqrt(90)) < 0.1
    assert round(sum(0.9**t for t in range(500)), 6) == 10 and round(1 / (1 - 0.81), 2) == 5.26


def test_q15():
    for rho, lam_r, s_r, total_r in ((0.2, 1.400, 0.468, 2.63), (0.5, 0.798, 0.603, 2.01)):
        z = stats.norm.ppf(1 - rho)
        lam = stats.norm.pdf(z) / rho
        s = math.sqrt(1 + z * lam - lam**2)
        assert round(lam, 3) == lam_r and round(s, 3) == s_r and round(lam / (1 - s), 2) == total_r
        rng = np.random.default_rng(8)
        mean, sd = 0.0, 1.0
        for _ in range(30):
            xs = rng.normal(mean, sd, 10_000)
            elite = np.sort(xs)[-int(rho * 10_000):]
            mean, sd = elite.mean(), elite.std()
        assert abs(mean - total_r) < 0.05
    assert round(stats.norm.ppf(0.8), 3) == 0.842 and round(1 + 0.8416 * 1.3998 - 1.3998**2, 3) == 0.219
    assert round(1 - 2 / math.pi, 3) == 0.363
