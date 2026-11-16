"""Every number printed in the answers to Book 20, chapter 25 (Generative Models): KL and reconstruction terms, bits
per dimension, a conjugate model's ELBO gaps and importance-weighted bounds, a linear VAE's collapse, GAN losses,
Wasserstein distances, the inception score, diffusion targets, schedules and loss floors, marginal velocities with
Euler sampling, and guidance on Gaussians and on a two-component mixture."""

import math

import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import logsumexp

NONNUMERIC = {}
LN2 = math.log(2)


def kl_diag(mu, sd):
    mu, sd = np.asarray(mu, float), np.asarray(sd, float)
    return 0.5 * (sd**2 + mu**2 - 1 - np.log(sd**2))


def test_q1():
    kl = kl_diag([1, 0, 0.5], [0.5, 1, 2])
    assert [round(v, 3) for v in kl] == [0.818, 0.0, 0.932] and round(kl.sum(), 2) == 1.75
    assert round(kl.sum() / LN2, 2) == 2.52 and round(kl_diag([0], [0.5])[0], 3) == 0.318
    rng = np.random.default_rng(0)
    z = rng.normal(1, 0.5, 400_000)
    mc = (stats.norm.logpdf(z, 1, 0.5) - stats.norm.logpdf(z)).mean()
    assert abs(mc - kl[0]) < 0.01


def bern_h(p):
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def test_q2():
    rec = -(math.log(0.9) + math.log(0.8) + math.log(0.6))
    assert round(rec, 3) == 0.839 and [round(-math.log(v), 3) for v in (0.9, 0.8, 0.6)] == [0.105, 0.223, 0.511]
    assert round(3 * LN2, 3) == 2.079 and round(LN2, 3) == 0.693
    hs = [bern_h(p) for p in (0.9, 0.2, 0.6)]
    assert [round(h, 3) for h in hs] == [0.325, 0.5, 0.673] and round(sum(hs), 3) == 1.498


def schedule():
    return np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))


def test_q3():
    ab = schedule()
    assert [round(ab[t - 1], 3) for t in (100, 250, 500)] == [0.897, 0.524, 0.079] and round(ab[-1] * 1e5, 1) == 4.0
    cross = int(np.argmax(ab < 0.5)) + 1
    assert cross == 260 and ab[258] > 0.5 > ab[259]
    approx = {t: 1e-4 * t + 1e-5 * t * t for t in (100, 250, 500, 1000)}
    assert [round(approx[t], 2) for t in (100, 250, 500, 1000)] == [0.11, 0.65, 2.55, 10.1]
    assert [round(math.exp(-approx[t]), 3) for t in (100, 250, 500)] == [0.896, 0.522, 0.078]
    t = (-10 + math.sqrt(100 + 4 * 69_314.7)) / 2
    assert round(t) == 258 and (ab > 0.5).mean() < 0.27


def test_q4():
    x0, x1 = np.array([0, 1.0]), np.array([2, -1.0])
    assert list(0.75 * x0 + 0.25 * x1) == [0.5, 0.5] and list(x1 - x0) == [2, -2]
    assert list(x0 + 1.0 * (x1 - x0)) == list(x1)


def test_q5():
    eu, ec = np.array([0.2, -0.1]), np.array([0.5, 0.1])
    guided = {w: eu + w * (ec - eu) for w in (0, 1, 3)}
    assert np.allclose(guided[0], eu) and np.allclose(guided[1], ec) and np.allclose(guided[3], [1.1, 0.5])
    assert np.allclose((1 + 2) * ec - 2 * eu, guided[3])


def test_q6():
    call = 0.04
    assert round(1000 * call, 6) == 40 and round(50 * call, 6) == 2 and round((2 * 25 - 1) * call, 6) == 1.96
    assert [round(2 * c * call, 6) for c in (1000, 50, 49)] == [80, 4, 3.92]


def test_q7():
    assert round(90 / (784 * LN2), 3) == 0.166 and round(25 / LN2, 1) == 36.1


def test_q8():
    per_image = 0.5 * (0.01 + 1 - 1 - math.log(0.01))
    assert round(per_image, 2) == 2.31 and round(math.log(10), 2) == 2.30 and round(math.log2(10), 2) == 3.32
    assert round(0.5 * (0.01 + 4.605), 2) == 2.31 and round(25 / per_image, 1) == 10.8
    assert round(per_image / math.log(2), 2) == 3.33
    rng = np.random.default_rng(1)
    mu = rng.standard_normal(200_000)
    assert abs(kl_diag(mu, np.full_like(mu, 0.1)).mean() - per_image) < 0.01


X = 2.0
LOGPX = stats.norm.logpdf(X, 0, math.sqrt(2))


def elbo(m, v):
    lik = -0.5 * math.log(2 * math.pi) - 0.5 * ((X - m) ** 2 + v)
    prior = -0.5 * math.log(2 * math.pi) - 0.5 * (m * m + v)
    return lik + prior + 0.5 * math.log(2 * math.pi * math.e * v)


def test_q9():
    assert round(LOGPX, 3) == -2.266 and abs(LOGPX - (-0.5 * math.log(4 * math.pi) - 1)) < 1e-12
    values = [elbo(1, 0.5), elbo(1, 1), elbo(0, 1)]
    assert [round(v, 3) for v in values] == [-2.266, -2.419, -3.419]
    assert [round(LOGPX - v, 3) for v in values] == [0.0, 0.153, 1.153]
    assert round(0.5 * (2 - 1 - LN2), 3) == 0.153 and round(0.5 * (2 + 2 - 1 - LN2), 3) == 1.153


def test_q10():
    d_loss = -math.log(0.9) - math.log(1 - 0.2)
    assert round(d_loss, 3) == 0.329 and round(-math.log(0.2), 3) == 1.609
    assert round(2 * LN2, 3) == 1.386 and round(LN2, 3) == 0.693


def test_q11():
    a, b = np.sort([0, 1, 3.0]), np.sort([2, 2, 5.0])
    assert list(abs(a - b)) == [2, 1, 2] and round(abs(a - b).mean(), 3) == 1.667
    assert abs(stats.wasserstein_distance(a, b) - 5 / 3) < 1e-12
    assert round(stats.wasserstein_distance(a, b + 0.1) - stats.wasserstein_distance(a, b), 6) == 0.1


def test_q12():
    m = np.array([3, 4.0])
    w = m / np.linalg.norm(m)
    assert np.allclose(w, [0.6, 0.8]) and w @ m == 5
    rng = np.random.default_rng(2)
    data, gen = rng.standard_normal((100_000, 2)), rng.standard_normal((100_000, 2)) + m
    assert abs(gen.mean(0) @ w - data.mean(0) @ w - 5) < 0.02
    assert round(10 * (1.5 - 1) ** 2, 6) == 2.5


def inception(probs):
    probs = np.asarray(probs)
    marg = probs.mean(0)
    return math.exp((probs * np.log(probs / marg)).sum(1).mean())


def test_q13():
    p = [0.9, 0.05, 0.05]
    balanced = [p, [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]]
    assert round(math.log(inception(balanced)), 3) == 0.704 and round(inception(balanced), 2) == 2.02
    assert round(inception([p, p, p]), 6) == 1.0 and round(inception(np.eye(3) * 0.999998 + 1e-6), 3) == 3.0
    assert round(0.9 * math.log(2.7), 3) == 0.894 and round(0.1 * math.log(0.15), 3) == -0.19


def test_q14():
    ab, xt, eps = 0.64, 0.8, 0.5
    x0 = (xt - math.sqrt(1 - ab) * eps) / math.sqrt(ab)
    assert round(x0, 3) == 0.625 and round(-eps / math.sqrt(1 - ab), 3) == -0.833
    assert round(math.sqrt(ab) * eps - math.sqrt(1 - ab) * x0, 3) == 0.025
    assert round((xt - (1 - ab) * eps) / ab, 3) == 0.969


def test_q15():
    ab = 0.64
    assert round((1 - ab) / ab, 4) == 0.5625 and round(ab / (1 - ab), 2) == 1.78
    assert [round(1 / snr, 6) for snr in (100, 0.01)] == [0.01, 100]
    rng = np.random.default_rng(3)
    x0, eps, err = rng.standard_normal(10_000), rng.standard_normal(10_000), 0.1 * rng.standard_normal(10_000)
    xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
    x0_hat = (xt - math.sqrt(1 - ab) * (eps + err)) / math.sqrt(ab)
    assert np.allclose((x0_hat - x0) ** 2, err**2 * (1 - ab) / ab)


def test_q16():
    assert 256 * 256 * 3 == 196_608 and 32 * 32 * 4 == 4096 and 196_608 // 4096 == 48
    assert (32 // 2) ** 2 == 256 and (256 // 16) ** 2 == 256 and 16 * 16 * 3 == 768 and 2 * 2 * 4 == 16
    d = 1152  # per-token costs: the patch projections against one block's 12 d^2
    assert round(768 * d / 1e6, 1) == 0.9 and round(12 * d * d / 1e6) == 16
    assert (256 // 8) ** 2 == 1024 and (1024 / 256) ** 2 == 16


def two_point_velocity(x, t):
    return (np.tanh(t * x / (1 - t) ** 2) - x) / (1 - t)


def test_q17():
    assert two_point_velocity(0.0, 0.5) == 0 and round(two_point_velocity(0.5, 0.5), 3) == 0.523
    assert round(math.tanh(1), 3) == 0.762
    rng = np.random.default_rng(4)
    t, n = 0.5, 2_000_000
    x1, x0 = rng.choice([-1.0, 1.0], n), rng.standard_normal(n)
    xt = (1 - t) * x0 + t * x1
    near = abs(xt - 0.5) < 0.005
    assert abs((x1 - x0)[near].mean() - two_point_velocity(0.5, 0.5)) < 0.03
    x = rng.standard_normal(1000)
    assert np.allclose(x + two_point_velocity(x, 0.0), 0)


def ppca_nll(w, s2, cov):
    big_c = w.reshape(2, 2) @ w.reshape(2, 2).T + s2 * np.eye(2)
    return np.linalg.slogdet(big_c)[1] + np.trace(np.linalg.solve(big_c, cov))


def test_q18():
    cov = np.diag([4, 0.5])
    rng = np.random.default_rng(5)
    for s2, expect in ((1.0, [1.732, 0.0]), (0.25, [1.936, 0.5])):
        best = min((optimize.minimize(ppca_nll, rng.standard_normal(4), args=(s2, cov)) for _ in range(5)),
                   key=lambda r: r.fun)
        sv = np.linalg.svd(best.x.reshape(2, 2))[1]
        assert [round(v, 3) for v in sv] == expect
        assert np.allclose(sv, np.sqrt(np.maximum(np.diag(cov) - s2, 0)), atol=1e-4)


def iwae(m, v, k, rng, reps=20_000):
    z = rng.normal(m, math.sqrt(v), (reps, k))
    lw = stats.norm.logpdf(X, z, 1) + stats.norm.logpdf(z) - stats.norm.logpdf(z, m, math.sqrt(v))
    return (logsumexp(lw, axis=1) - math.log(k)).mean()


def test_q19():
    rng = np.random.default_rng(0)
    prior = [iwae(0, 1, k, rng) for k in (1, 10, 100, 1000)]
    shifted = [iwae(1, 1, k, rng) for k in (1, 10, 100, 1000)]
    assert abs(prior[0] - elbo(0, 1)) < 0.03 and abs(shifted[0] - elbo(1, 1)) < 0.01
    assert [round(v, 3) for v in prior[1:]] == [-2.334, -2.272, -2.266]
    assert [round(v, 3) for v in shifted[1:]] == [-2.273, -2.266, -2.266]
    assert round(shifted[1] - LOGPX, 3) == -0.008 and round(LOGPX - prior[1], 2) == 0.07


def js(theta):
    def f(x):
        return stats.norm.pdf(x) * np.logaddexp(0, theta * x - theta * theta / 2)

    return LN2 - integrate.quad(f, -40, 40, limit=400, points=[0, theta / 2])[0]


def test_q20():
    vals = [js(t) for t in (1, 2, 5, 10)]
    assert [round(v, 3) for v in vals[:3]] == [0.111, 0.337, 0.676] and round(vals[3], 4) == 0.6931
    h = 1e-4
    der = [(js(t + h) - js(t - h)) / (2 * h) for t in (1, 2, 5, 10)]
    assert [round(d, 3) for d in der[:3]] == [0.199, 0.225, 0.024] and round(der[3] * 1e6, 1) == 2.2
    assert 0.5 < der[3] / der[2] / math.exp(-(100 - 25) / 8) < 2


def two_point_floor(ab, rng, n=400_000):
    x0, eps = rng.choice([-1.0, 1.0], n), rng.standard_normal(n)
    xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
    mean_x0 = np.tanh(math.sqrt(ab) * xt / (1 - ab))
    eps_hat = (xt - math.sqrt(ab) * mean_x0) / math.sqrt(1 - ab)
    return ((eps - eps_hat) ** 2).mean()


def exact_two_point_floor(ab):
    a, s = math.sqrt(ab), math.sqrt(1 - ab)

    def f(x):
        dens = 0.5 * (stats.norm.pdf(x, a, s) + stats.norm.pdf(x, -a, s))
        return dens * (1 - np.tanh(a * x / (1 - ab)) ** 2)

    return ab / (1 - ab) * integrate.quad(f, -12, 12, limit=400)[0]


def test_q21():
    rng = np.random.default_rng(0)
    for ab in (0.99, 0.5, 0.01):
        x0, eps = rng.standard_normal(400_000), rng.standard_normal(400_000)
        xt = math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
        assert abs(((eps - math.sqrt(1 - ab) * xt) ** 2).mean() - ab) < 0.01
    floors = [two_point_floor(ab, rng) for ab in (0.99, 0.5, 0.01)]
    exact = [exact_two_point_floor(ab) for ab in (0.99, 0.5, 0.01)]
    assert exact[0] < 1e-12 and round(exact[1], 3) == 0.450 and round(exact[2], 4) == 0.0100
    assert floors[0] < 1e-12 and abs(floors[1] - exact[1]) < 0.005 and abs(floors[2] - exact[2]) < 1e-4


def test_q22():
    ab = schedule()[-1]
    d = 256 * 256 * 3
    assert round(ab * 1e5, 1) == 4.0 and round(math.sqrt(ab), 4) == 0.0064 and round(math.sqrt(d), 1) == 443.4
    assert round(math.sqrt(ab * d), 2) == 2.82 and round(1 / math.sqrt(d), 4) == 0.0023
    assert round(math.sqrt(ab * 64 * 64 * 3), 2) == 0.70
    rng = np.random.default_rng(6)
    x0 = rng.standard_normal(d)
    proj = [(math.sqrt(ab) * x0 + rng.standard_normal(d)) @ x0 / np.linalg.norm(x0) for _ in range(200)]
    assert abs(np.mean(proj) - math.sqrt(ab * d)) < 0.2


POINTS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1.0]])


def four_point_velocity(x, t):
    d = x[:, None, :] - t * POINTS[None]
    lw = -(d**2).sum(-1) / (2 * (1 - t) ** 2)
    w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
    return (w @ POINTS - x) / (1 - t)


def euler(n_steps, rng, n=20_000):
    x = rng.standard_normal((n, 2))
    ts = np.linspace(0, 1, n_steps + 1)
    for a, b in zip(ts[:-1], ts[1:], strict=True):
        x = x + (b - a) * four_point_velocity(x, a)
    dist = np.sqrt(((x[:, None, :] - POINTS[None]) ** 2).sum(-1))
    return dist.min(1).mean(), np.bincount(dist.argmin(1), minlength=4) / n, x


def test_q23():
    rng = np.random.default_rng(0)
    d1, _, x = euler(1, rng)
    assert np.allclose(x, 0) and round(d1, 3) == 1.414
    results = {n: euler(n, rng) for n in (2, 5, 20, 100)}
    assert round(results[2][0], 3) == 0.690 and round(results[5][0], 3) == 0.034
    assert results[20][0] < 1e-3 and results[100][0] < 1e-3
    for n in (2, 5, 20, 100):
        assert abs(results[n][1] - 0.25).max() < 0.01


def test_q24():
    for s, mean, var in ((1, 1.0, 0.5), (4, 1.6, 0.2)):
        assert round(2 * s / (1 + s), 6) == mean and round(1 / (1 + s), 6) == var
        x = np.linspace(-3, 4, 7)
        assert np.allclose(-x + s * (2 - x), -(1 + s) * (x - mean))
    assert round(math.sqrt(0.5), 2) == 0.71 and round(math.sqrt(0.2), 2) == 0.45


TAU2 = 0.25
MUS = np.array([-2.0, 2.0])


def guided_score(x, sig, w):
    v = TAU2 + sig * sig
    lw = -((x[:, None] - MUS) ** 2) / (2 * v)
    r = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
    s_u = (r * (MUS - x[:, None])).sum(1) / v
    s_c = (2 - x) / v
    return s_u + w * (s_c - s_u)


def guided_ode(w, rng, n=8000, smax=80.0, steps=1500):
    grid = np.append(np.geomspace(smax, 1e-3, steps), 0.0)
    x = rng.standard_normal(n) * math.sqrt(smax**2 + TAU2)
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        k1 = -a * guided_score(x, a, w)
        xe = x + (b - a) * k1
        x = x + (b - a) * 0.5 * (k1 - b * guided_score(xe, b, w))
    return x


def tilted(w):
    def log_f(x):
        lpu = np.logaddexp(-((x + 2) ** 2) / (2 * TAU2), -((x - 2) ** 2) / (2 * TAU2)) + math.log(0.5)
        return w * (-((x - 2) ** 2) / (2 * TAU2)) + (1 - w) * (lpu - math.log(0.5))

    z = integrate.quad(lambda x: np.exp(log_f(x)), -10, 10, points=[2])[0]
    m = integrate.quad(lambda x: x * np.exp(log_f(x)), -10, 10, points=[2])[0] / z
    v = integrate.quad(lambda x: (x - m) ** 2 * np.exp(log_f(x)), -10, 10, points=[2])[0] / z
    return m, math.sqrt(v)


def test_q25():
    rng = np.random.default_rng(0)
    for w, mean, sd in ((1, 1.99, 0.50), (3, 2.50, 0.31), (7, 2.99, 0.25)):
        x = guided_ode(w, rng)
        assert abs(x.mean() - mean) < 0.02 and abs(x.std() - sd) < 0.02
        tm, ts = tilted(w)
        assert round(tm, 2) == 2.0 and round(ts, 2) == 0.5
    assert round(2 * 0.5 / 80, 4) == 0.0125 and 4 / math.sqrt(TAU2) == 8
