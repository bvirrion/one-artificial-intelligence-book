"""Every number printed in the answers to Book 20, chapter 7 (Optimisation): closed forms, then the runs they predict."""

import math

import numpy as np
from scipy import optimize

NONNUMERIC = {}


def gd(grad, x0, eta, steps):
    x = np.array(x0, dtype=float)
    for _ in range(steps):
        x = x - eta * grad(x)
    return x


def test_q1():
    f = lambda v, w: (1 - v * w) ** 2  # noqa: E731
    assert f(1, 1) == 0 and f(-1, -1) == 0 and f(0, 0) == 1
    r = np.random.default_rng(0)
    x, y = r.standard_normal((50, 3)), r.choice([-1, 1], 50)
    losses = {
        "sq": lambda w: np.mean((y - x @ w) ** 2),
        "log": lambda w: np.mean(np.log1p(np.exp(-y * (x @ w)))),
        "hinge": lambda w: np.mean(np.maximum(0, 1 - y * (x @ w))),
    }
    for loss in losses.values():
        for _ in range(500):
            a, b, t = r.standard_normal(3) * 3, r.standard_normal(3) * 3, r.random()
            assert loss(t * a + (1 - t) * b) <= t * loss(a) + (1 - t) * loss(b) + 1e-12


def test_q2():
    out = {}
    for eta in (0.05, 0.1, 0.15, 0.2, 0.25):
        xs = [1.0]
        for _ in range(20):
            xs.append(xs[-1] - eta * 10 * xs[-1])
        out[eta] = xs
    assert math.isclose(out[0.05][1], 0.5) and out[0.1][1] == 0
    assert math.isclose(out[0.15][1], -0.5) and abs(out[0.15][20]) < 1e-5
    assert all(abs(abs(v) - 1) < 1e-12 for v in out[0.2])
    assert abs(out[0.25][20]) > 1000


def test_q3():
    m = lambda x: min(x**2, (x - 2) ** 2)  # noqa: E731
    assert m(0) == 0 and m(2) == 0 and m(1) == 1
    r = np.random.default_rng(1)
    big = lambda x: max(x**2, (x - 2) ** 2)  # noqa: E731
    for _ in range(1000):
        a, b, t = r.normal(0, 5), r.normal(0, 5), r.random()
        assert big(t * a + (1 - t) * b) <= t * big(a) + (1 - t) * big(b) + 1e-9


def test_q4():
    g = np.array([3.0, 4.0])
    byn = g / np.linalg.norm(g)
    byv = np.clip(g, -1, 1)
    assert np.allclose(byn, [0.6, 0.8]) and np.allclose(byv, [1, 1]) and round(np.linalg.norm(byv), 2) == 1.41
    ang = math.degrees(math.acos(g @ byv / (5 * np.linalg.norm(byv))))
    assert round(ang, 1) == 8.1 and math.isclose(math.cos(math.radians(ang)), 7 / (5 * math.sqrt(2)))


def test_q5():
    assert 2 / math.sqrt(64) == 0.25 and (2 / 0.1) ** 2 == 400
    g = np.random.default_rng(2).normal(0, 2, (20_000, 64)).mean(1)
    assert abs(g.std() - 0.25) < 0.005
    assert round(math.sqrt(400 / 64), 1) == 2.5


def test_q6():
    v, steps = 0.0, []
    for _ in range(40):
        v = 0.9 * v + 1.0
        steps.append(0.01 * v)
    assert abs(steps[-1] - 0.1) < 0.002
    t = next(i + 1 for i, s in enumerate(steps) if s >= 0.09 - 1e-12)
    assert t == 22 and round(0.9**21, 3) == 0.109 and round(0.9**22, 3) == 0.098
    assert round(math.log(0.1) / math.log(0.99)) == 229 and round(0.99**230, 2) == 0.10


def test_q7():
    r = np.random.default_rng(3)
    a = np.diag([1.0, 4.0])

    def adam(scale, steps=200, eta=0.01, eps=1e-8):
        w, m, v = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)
        for t in range(1, steps + 1):
            g = scale * (a @ w + 0.1 * r.standard_normal(2))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w = w - eta * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + eps)
        return w

    r = np.random.default_rng(3)
    w1 = adam(1.0)
    r = np.random.default_rng(3)
    w10 = adam(10.0)
    assert np.allclose(w1, w10, atol=1e-5)
    s1 = gd(lambda w: a @ w, [1, 1], 0.4, 30)
    s10 = gd(lambda w: 10 * a @ w, [1, 1], 0.4, 30)
    assert np.abs(s1).max() < 1e-3 and np.abs(s10).max() > 1e10


def test_q8():
    lmax, lmin = 200, 2
    assert 2 / lmax == 0.01 and math.isclose(2 / (lmax + lmin), 0.0099, rel_tol=1e-3)
    rate = 198 / 202
    assert round(rate, 3) == 0.980 and round(math.log(1e-6) / math.log(rate)) == 691
    assert round(math.log(1e-6) / math.log(0.99)) == 1375
    grad = lambda z: np.array([2 * z[0], 200 * z[1]])  # noqa: E731
    z = gd(grad, [1, 1], 2 / 202, 691)
    assert np.linalg.norm(z) <= 1.0001e-6 * math.sqrt(2)
    assert np.abs(gd(grad, [1, 1], 0.0101, 500)).max() > 1
    assert np.allclose(gd(lambda u: 2 * u, [1, 1], 0.5, 1), 0)


def test_q9():
    z = np.array([1.0, 1.0])
    ys = []
    for _ in range(10):
        z = z - 0.0095 * np.array([2 * z[0], 200 * z[1]])
        ys.append(z[1])
    assert round(z[0], 3) == 0.825 and round(z[1], 3) == 0.349
    assert all(np.sign(ys[i]) != np.sign(ys[i + 1]) for i in range(9))


def test_q10():
    for eta, var, excess in ((0.1, 0.0526, 0.026), (0.05, 0.0256, 0.0128)):
        v = eta / (2 - eta)
        assert round(v, 4) == var and round(v / 2, len(str(excess)) - 2) == excess
    r = np.random.default_rng(4)
    w = np.zeros(4000)
    for _ in range(3000):
        w = w - 0.1 * (w + r.standard_normal(4000))
    assert abs(w.var() - 0.0526) < 0.004


def test_q11():
    x = np.array([1.0, 2.0, 2.0])
    w = x / (x @ x)
    assert np.allclose(w, np.array([1, 2, 2]) / 9) and math.isclose(w @ w, 1 / 9) and math.isclose(w @ x, 1)
    assert np.allclose((np.linalg.pinv(x[None, :]) @ np.array([1.0])).ravel(), w)
    c, h = 1.0, 1e-6
    assert abs(((c + h) ** 2 / 9 - (c - h) ** 2 / 9) / (2 * h) - 2 / 9) < 1e-8
    res = optimize.linprog(np.ones(6), A_eq=[np.r_[x, -x]], b_eq=[1], bounds=[(0, None)] * 6)
    assert math.isclose(res.fun, 0.5)
    assert math.isclose(1 / 9, (2 / 9) / 2) and math.isclose(1 / math.sqrt(9) , 1 / 3)  # multiplier by scaling
    for a in (0.0, 0.2, 0.5):
        wv = np.array([0.0, a, 0.5 - a])
        assert math.isclose(wv @ x, 1) and math.isclose(np.abs(wv).sum(), 0.5)


def proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    k = np.arange(1, v.size + 1)
    rho = k[u - (css - 1) / k > 0].max()
    tau = (css[rho - 1] - 1) / rho
    return np.maximum(v - tau, 0), tau


def test_q12():
    p, tau = proj_simplex(np.array([0.5, 0.4, 0.4]))
    assert np.allclose(p, [0.4, 0.3, 0.3]) and math.isclose(tau, 0.1)
    v = np.array([1.0, 0.2, -0.5])
    p, tau = proj_simplex(v)
    assert np.allclose(p, [0.9, 0.1, 0]) and math.isclose(tau, 0.1) and round(0.7 / 3, 3) == 0.233
    assert (v - 0.7 / 3 < 0).sum() == 2  # the three-coordinate guess leaves two negatives
    vs = np.sort(v)[::-1]
    taus = [(vs[:k].sum() - 1) / k for k in (1, 2, 3)]
    assert max(k for k in (1, 2, 3) if vs[k - 1] > taus[k - 1]) == 2
    naive = np.maximum(v, 0) / np.maximum(v, 0).sum()
    assert np.allclose(naive.round(2), [0.83, 0.17, 0]) and np.linalg.norm(naive - v) > np.linalg.norm(p - v)
    res = optimize.minimize(lambda q: ((q - v) ** 2).sum(), np.ones(3) / 3, constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1}],
                            bounds=[(0, 1)] * 3)
    assert np.allclose(res.x, p, atol=1e-5)


def test_q13():
    r = np.random.default_rng(5)
    x = r.standard_normal((40, 2))
    y = np.sign(x @ np.array([1.0, -0.5]))
    w = np.zeros(2)
    norms, losses = {}, {}
    for t in range(1, 100_001):
        z = y * (x @ w)
        w = w + 0.5 * ((y / (1 + np.exp(z)))[:, None] * x).mean(0)
        if t in (1000, 10_000, 100_000):
            norms[t] = np.linalg.norm(w)
            losses[t] = np.mean(np.log1p(np.exp(-y * (x @ w))))
    assert losses[1000] > losses[10_000] > losses[100_000] > 0
    assert norms[1000] < norms[10_000] < norms[100_000]
    gain1, gain2 = norms[10_000] - norms[1000], norms[100_000] - norms[10_000]
    assert gain2 < 2 * gain1  # roughly logarithmic: equal gains per factor of 10


def test_q14():
    df = lambda x: 4 * x**3 - 8 * x + 1  # noqa: E731
    f = lambda x: x**4 - 4 * x**2 + x  # noqa: E731
    roots = np.sort(np.roots([4, 0, -8, 1]).real)
    assert np.allclose(roots.round(3), [-1.473, 0.126, 1.347])
    assert 12 * roots[1] ** 2 - 8 < 0
    a = gd(df, [2.0], 0.01, 3000)[0]
    b = gd(df, [-2.0], 0.01, 3000)[0]
    assert round(a, 3) == 1.347 and round(f(a), 2) == -2.62 and round(b, 3) == -1.473 and round(f(b), 2) == -5.44
    assert round(f(a) - f(b), 1) == 2.8
    assert gd(df, [roots[1] + 1e-3], 0.01, 3000)[0] > 1 and gd(df, [roots[1] - 1e-3], 0.01, 3000)[0] < -1


def test_q15():
    eps = 1e-8
    g = np.array([1e-6, 100.0])
    step = g / (np.abs(g) + eps)
    assert round(step[0], 3) == 0.990 and round(step[1], 6) == 1.0
    assert math.isclose(1e-8 / (1e-8 + eps), 0.5)


def test_q16():
    lam = 0.5
    assert 3 / (1 + lam) == 2
    res = optimize.minimize_scalar(lambda w: 0.5 * (w - 3) ** 2, bounds=(-2, 2), method="bounded")
    assert abs(res.x - 2) < 1e-4
    mu = (3 - 2) / 2
    assert mu == lam
    assert 3 - 2 == lam * 2  # multiplier of |w| - 2 <= 0 is lam * r = 1
    assert optimize.minimize_scalar(lambda w: 0.5 * (w - 3) ** 2, bounds=(-5, 5), method="bounded").x - 3 < 1e-4


def test_q17():
    x, seq = 1.0, []
    for _ in range(8):
        x = round(x - 0.3 * np.sign(x), 12)
        seq.append(x)
    assert seq == [0.7, 0.4, 0.1, -0.2, 0.1, -0.2, 0.1, -0.2]
    x = 1.0
    for t in range(1, 100_001):
        x -= 0.3 / t * np.sign(x)
    assert abs(x) < 1e-3


def test_q18():
    h = np.array([[802.0, -400.0], [-400.0, 200.0]])
    ev = np.linalg.eigvalsh(h)
    assert round(ev[1], 1) == 1001.6 and round(ev[0], 3) == 0.399 and round(ev[1] / ev[0]) == 2508
    assert math.isclose(np.trace(h), 1002) and math.isclose(np.linalg.det(h), 400)
    assert round(2 / ev[1], 4) == 0.0020
    c = 1 - 0.00199 * ev[0]
    assert round(c, 4) == 0.9992 and round(math.log(1e-6) / math.log(c), -2) == 17_400
    assert abs(1 - 0.002 * ev[1]) > 1 and abs(1 - 0.00199 * ev[1]) < 1  # 0.002 is just past the limit
    for xv, cond in ((0.0, 100), (0.5, 402), (1.0, 2508), (-1.0, 2508)):
        hv = np.array([[2 + 800 * xv**2, -400 * xv], [-400 * xv, 200.0]])
        e = np.linalg.eigvalsh(hv)
        assert math.isclose(np.linalg.det(hv), 400) and round(e[1] / e[0]) == cond
    assert np.allclose(np.linalg.eigvalsh(np.array([[802.0, 400.0], [400.0, 200.0]])), ev)

    def g(z):
        return np.array([-2 * (1 - z[0]) - 400 * z[0] * (z[1] - z[0] ** 2), 200 * (z[1] - z[0] ** 2)])

    z = np.array([-1.2, 1.0])
    steps = 0
    while np.linalg.norm(z - 1) >= 1e-3 and steps < 30_000:
        z = z - 0.001 * g(z)
        steps += 1
    assert 16_000 < steps < 18_000
    res = optimize.minimize(optimize.rosen, [-1.2, 1.0], jac=optimize.rosen_der, method="BFGS")
    assert 25 <= res.nit <= 40 and np.allclose(res.x, 1, atol=1e-4)


def sgd_lsq(noise, eta, steps, seed=0):
    r = np.random.default_rng(seed)
    x = r.standard_normal((100, 10))
    y = x @ r.standard_normal(10) + noise * r.standard_normal(100)
    wls = np.linalg.lstsq(x, y, rcond=None)[0]
    w = np.zeros(10)
    rr = np.random.default_rng(seed + 1)
    dist = []
    for t in range(steps):
        i = rr.integers(100)
        w -= eta * (x[i] @ w - y[i]) * x[i]
        if t >= steps // 2 and t % 100 == 0:
            dist.append(np.linalg.norm(w - wls))
    return np.array(dist)


def test_q19():
    assert sgd_lsq(0.0, 0.02, 50_000)[-1] < 1e-12
    d = sgd_lsq(0.1, 0.02, 60_000)
    assert 0.02 < np.sqrt(np.mean(d**2)) < 0.04
    d4 = sgd_lsq(0.1, 0.005, 200_000)
    ratio = np.sqrt(np.mean(d**2)) / np.sqrt(np.mean(d4**2))
    assert 1.6 < ratio < 2.5


def test_q20():
    v = 0.1 / 1.9
    assert round(v * 19 / 10_000 * 1e4, 2) == 1.0 and round(v / 1e-4) == 526
    r = np.random.default_rng(6)
    reps, burn, t_avg = 1000, 500, 10_000
    w, s = np.zeros(reps), np.zeros(reps)
    for t in range(burn + t_avg):
        w = w - 0.1 * (w + r.standard_normal(reps))
        if t >= burn:
            s += w
    avg = s / t_avg
    assert abs(avg.var() - 1e-4) < 1.5e-5 and abs(w.var() - v) < 0.006
    assert round(avg.var() / (v / t_avg)) in (17, 18, 19, 20, 21)


def test_q21():
    k = np.arange(1, 7)
    lam = optimize.brentq(lambda la: (k * np.exp(la * k)).sum() / np.exp(la * k).sum() - 4.5, -5, 5)
    p = np.exp(lam * k) / np.exp(lam * k).sum()
    assert round(lam, 3) == 0.371 and np.allclose(p.round(3), [0.054, 0.079, 0.114, 0.165, 0.240, 0.347])
    h = -(p * np.log2(p)).sum()
    assert round(h, 2) == 2.33
    r = np.random.default_rng(7)
    for _ in range(200):
        q = r.dirichlet(np.ones(6))
        # move q onto the mean-4.5 plane with sum 1, staying positive
        a = np.vstack([np.ones(6), k])
        q = q - a.T @ np.linalg.solve(a @ a.T, a @ q - [1, 4.5])
        if (q > 0).all():
            assert -(q * np.log2(q)).sum() <= h + 1e-9


def test_q22():
    x, t = 1.0, 0
    while x > 0.01:
        x -= 0.4 * x**3
        t += 1
    assert t == 12_492 and round((1e4 - 1) / 0.8) == 12_499
    assert math.isclose(1 - 4 / 12, 2 / 3) and round(1 / (12 * 0.01**2)) == 833


def test_q23():
    z = np.array([1.0, 0.0])
    for _ in range(100):
        z = np.array([z[0] - 0.1 * z[1], z[1] + 0.1 * z[0]])
    assert round(np.linalg.norm(z), 2) == 1.64 and round(1.01**50, 2) == 1.64
    assert round(math.sqrt(1.01), 3) == 1.005
    z, top = np.array([1.0, 0.0]), 0
    for _ in range(10_000):
        x = z[0] - 0.1 * z[1]
        z = np.array([x, z[1] + 0.1 * x])
        top = max(top, np.linalg.norm(z))
    assert top < 1.1
    m = np.array([[1, -0.1], [0.1, 1 - 0.01]])
    assert math.isclose(np.linalg.det(m), 1) and np.allclose(np.abs(np.linalg.eigvals(m)), 1)
    z = np.array([1.0, 0.0])
    for _ in range(2000):
        half = z + 0.1 * np.array([-z[1], z[0]])
        z = z + 0.1 * np.array([-half[1], half[0]])
    assert np.linalg.norm(z) < 0.01


def test_q24():
    r = np.random.default_rng(8)
    x = r.standard_normal((500, 5)) * np.array([4.0, 1, 1, 1, 1])
    lmax = np.linalg.eigvalsh(x.T @ x / 500).max()
    x = x * math.sqrt(20 / lmax)
    assert math.isclose(np.linalg.eigvalsh(x.T @ x / 500).max(), 20)
    y = r.choice([0.0, 1.0], 500)
    for w in (np.zeros(5), r.standard_normal(5)):
        s = 1 / (1 + np.exp(-(x @ w)))
        h = x.T @ (x * (s * (1 - s))[:, None]) / 500
        assert np.linalg.eigvalsh(h).max() <= 5 + 1e-9
    assert math.isclose(np.linalg.eigvalsh(x.T @ x / 500).max() / 4, 5)
    grad = lambda w: x.T @ (1 / (1 + np.exp(-(x @ w))) - y) / 500  # noqa: E731
    loss = lambda w: np.mean(np.logaddexp(0, x @ w) - y * (x @ w))  # noqa: E731
    w, prev = np.zeros(5), np.inf
    for _ in range(300):
        w = w - 0.2 * grad(w)
        assert loss(w) <= prev + 1e-12
        prev = loss(w)
    v = r.standard_normal(5)
    for _ in range(60):
        v = x.T @ (x @ v) / 500
        v /= np.linalg.norm(v)
    assert math.isclose(v @ (x.T @ (x @ v)) / 500, 20, rel_tol=1e-6)


def test_q25():
    big, small = 100.0, 1.0
    eta = 4 / (math.sqrt(big) + math.sqrt(small)) ** 2
    beta = ((10 - 1) / (10 + 1)) ** 2
    assert round(eta, 4) == 0.0331 and round(beta, 3) == 0.669 and round(math.sqrt(beta), 3) == 0.818
    assert round(math.log(1e-6) / math.log(9 / 11)) == 69 and round(math.log(1e-6) / math.log(99 / 101)) == 691
    for lam in np.linspace(small, big, 50):
        roots = np.roots([1, -(1 + beta - eta * lam), beta])
        assert np.allclose(np.abs(roots), math.sqrt(beta), atol=1e-6)
    lam = np.array([small, big])
    w, wp, n_hb = np.ones(2), np.ones(2), 0
    while np.linalg.norm(w) >= math.sqrt(2) * 1e-6:  # a 10^6 reduction from |w0| = sqrt 2
        w, wp = w - eta * lam * w + beta * (w - wp), w
        n_hb += 1
    w, n_gd = np.ones(2), 0
    while np.linalg.norm(w) >= math.sqrt(2) * 1e-6:
        w = w - 2 / (big + small) * lam * w
        n_gd += 1
    assert n_hb == 93 and n_gd == 691
