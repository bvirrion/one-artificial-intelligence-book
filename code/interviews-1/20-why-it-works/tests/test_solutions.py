"""Every number printed in the answers to Book 20, chapter 20 (Why Deep Learning Works): closed forms, seeded
random-features regressions, implicit-bias runs, tangent kernels at finite and infinite width, and a risk simulation."""

import math

import numpy as np
import torch
from scipy.optimize import linprog

NONNUMERIC = {}
D64 = torch.float64


def test_q1():
    x, y = np.array([1.0, 2.0]), 5.0
    mn = x * y / (x @ x)
    assert np.allclose(mn, [1, 2]) and round(np.linalg.norm(mn), 2) == 2.24
    w = np.array([3.0, -1.0])
    for _ in range(2000):
        w = w - 0.1 * x * (x @ w - y)
    assert np.allclose(w, [3.8, 0.6]) and round(np.linalg.norm(w - mn), 2) == 3.13 and round(7 / math.sqrt(5), 2) == 3.13
    assert np.allclose(np.array([0.0, 5.0]) + x * (5 - 10) / 5, [-1, 3])


def test_q2():
    s2 = np.array([100.0, 1.0, 0.01])
    f1, f2 = s2 / (s2 + 1), s2 / (s2 + 0.01)
    assert np.allclose(f1.round(4), [0.9901, 0.5, 0.0099]) and round(f1.sum(), 2) == 1.50
    assert np.allclose(f2.round(4), [0.9999, 0.9901, 0.5]) and round(f2.sum(), 2) == 2.49
    assert round((s2 / (s2 + 0.1)).sum(), 2) == 2.0


def test_q3():
    def grad(x):
        a = torch.tensor(1.0, dtype=D64, requires_grad=True)
        b = torch.tensor(1.0, dtype=D64, requires_grad=True)
        (a * torch.tanh(b * x)).backward()
        return torch.stack([a.grad, b.grad])

    g5, g1 = grad(0.5), grad(1.0)
    assert [round(v, 3) for v in g5.tolist()] == [0.462, 0.393] and [round(v, 3) for v in g1.tolist()] == [0.762, 0.420]
    assert [round((u @ v).item(), 3) for u, v in [(g5, g1), (g5, g5), (g1, g1)]] == [0.517, 0.368, 0.756]
    gram = torch.stack([g5, g1, grad(0.2)])
    assert torch.linalg.matrix_rank(gram @ gram.T).item() == 2


def test_q4():
    k = np.array([[2.0, 1], [1, 2]])
    alpha = np.linalg.solve(k, [1.0, 0])
    assert np.allclose(alpha, [2 / 3, -1 / 3]) and math.isclose(alpha @ [1, 0.5], 0.5) and np.allclose(k @ alpha, [1, 0])
    ridge = np.linalg.solve(k + np.eye(2), [1.0, 0])
    assert np.allclose(ridge, [3 / 8, -1 / 8]) and math.isclose(ridge @ [1, 0.5], 0.3125)


def test_q5():
    under = [0.25 * p / (100 - p - 1) for p in (50, 90, 98)]
    over = [0.25 * 100 / (p - 100 - 1) for p in (102, 200, 1000)]
    assert [round(v, 3) for v in under] == [0.255, 2.5, 24.5] and [round(v, 3) for v in over] == [25.0, 0.253, 0.028]
    assert [round(1 - 100 / p, 2) for p in (102, 200, 1000)] == [0.02, 0.5, 0.9]
    rng = np.random.default_rng(0)
    traces = [np.trace(np.linalg.inv(x.T @ x)) for x in rng.standard_normal((3000, 100, 50))]
    assert abs(np.mean(traces) / (50 / 49) - 1) < 0.01


def test_q6():
    rng = np.random.default_rng(0)
    smin = {p: np.linalg.svd(rng.standard_normal((100, p)), compute_uv=False).min() for p in (50, 90, 100, 110, 200, 400)}
    assert [round(smin[p], 2) for p in (50, 90, 110, 200)] == [3.10, 0.73, 0.48, 4.33]
    assert round(smin[100], 3) == 0.013 and round(smin[400], 1) == 10.0 and round(smin[50] / smin[100], -1) == 240
    assert [round(abs(math.sqrt(p) - 10), 2) for p in (50, 90, 110, 200)] == [2.93, 0.51, 0.49, 4.14]


def diagonal_net(a_mat, y, alpha, eta=0.002):
    d = a_mat.shape[1]
    u, v = np.full(d, alpha), np.full(d, alpha)
    step = 0
    while step < 400_000:
        r = a_mat @ (u * u - v * v) - y
        if np.abs(r).max() < 1e-9:
            break
        g = a_mat.T @ r
        u, v = u - eta * 2 * u * g, v + eta * 2 * v * g
        step += 1
    return u * u - v * v, step


def test_q7():
    rng = np.random.default_rng(0)
    a_mat = rng.standard_normal((8, 20))
    sparse = np.zeros(20)
    sparse[3] = 2.0
    y = a_mat @ sparse
    l2 = np.linalg.pinv(a_mat) @ y
    res = linprog(np.ones(40), A_eq=np.hstack([a_mat, -a_mat]), b_eq=y, bounds=[(0, None)] * 40)
    l1 = res.x[:20] - res.x[20:]
    assert np.allclose(l1, sparse, atol=1e-7) and round(np.abs(l2).sum(), 2) == 3.87 and round(l2[3], 2) == 0.54
    small, s_steps = diagonal_net(a_mat, y, 0.01)
    big, b_steps = diagonal_net(a_mat, y, 1.0)
    assert round(np.abs(small).sum(), 2) == 2.08 and round(np.linalg.norm(small - sparse), 2) == 0.11
    assert round(small[3], 2) == 1.91 and round(np.linalg.norm(big - l2), 3) == 0.003
    assert round(s_steps, -3) == 77_000 and b_steps == 376


def test_q8():
    units = [(4.0, 0.25), (0.5, 2.0)]
    assert 4 * 0.25 / 2 + 4 * 0.25 / 2 == 4 * 0.25  # splitting along one direction costs the same
    assert sum(a * w for a, w in units) == 2.0 and round(sum(a * a + w * w for a, w in units) / 2, 2) == 10.16
    cs = np.linspace(0.01, 10, 100_000)
    best = (0.5 * ((4 / cs) ** 2 + (0.25 * cs) ** 2)).min()
    assert abs(best - 1.0) < 1e-6
    assert [round(a * a - w * w, 2) for a, w in units] == [15.94, -3.75]
    g = torch.Generator().manual_seed(0)
    x = torch.randn(30, 3, generator=g, dtype=D64)
    target = torch.randn(30, generator=g, dtype=D64)
    w = torch.randn(4, 3, generator=g, dtype=D64).requires_grad_()
    a = torch.randn(4, generator=g, dtype=D64).requires_grad_()
    before = (a**2 - (w**2).sum(1)).detach()
    for _ in range(2000):
        loss = ((torch.relu(x @ w.T) @ a - target) ** 2).mean()
        ga, gw = torch.autograd.grad(loss, [a, w])
        with torch.no_grad():
            a -= 1e-4 * ga
            w -= 1e-4 * gw
    assert ((a**2 - (w**2).sum(1)).detach() - before).abs().max().item() < 1e-3
    assert math.isclose(1.5 * 8 ** (2 / 3), 0.5 * 3 * 4, rel_tol=1e-12)


def test_q9():
    pos = np.array([[1.0, 3], [3, 1]])
    u = np.array([1, 1]) / math.sqrt(2)
    assert round((pos @ u).min(), 2) == 2.83 and (pos @ [1, 0]).min() == 1
    assert np.allclose(pos.sum(0), [4, 4]) and round((pos @ np.array([3, 1])).min() / math.sqrt(10), 2) == 1.90
    th = np.linspace(0, math.pi / 2, 100_001)
    dirs = np.c_[np.cos(th), np.sin(th)]
    assert abs(th[(pos @ dirs.T).min(0).argmax()] - math.pi / 4) < 1e-4


def random_features(p, lam, n=100, d=20, reps=20):
    errs, norms = [], []
    for r in range(reps):
        g = np.random.default_rng(r)
        beta = g.standard_normal(d) / math.sqrt(d)
        x, xt = g.standard_normal((n, d)), g.standard_normal((2000, d))
        y, yt = x @ beta + 0.5 * g.standard_normal(n), xt @ beta
        w = g.standard_normal((d, p)) / math.sqrt(d)
        f, ft = np.maximum(x @ w, 0), np.maximum(xt @ w, 0)
        coef = np.linalg.pinv(f) @ y if lam == 0 else np.linalg.solve(f.T @ f + lam * n * np.eye(p), f.T @ y)
        errs.append(np.mean((ft @ coef - yt) ** 2))
        norms.append(np.linalg.norm(coef))
    return np.median(errs), np.median(norms)


def test_q10():
    ps = (10, 50, 80, 100, 120, 200, 1000)
    plain = {p: random_features(p, 0.0) for p in ps}
    ridge = {p: random_features(p, 0.01)[0] for p in ps}
    assert [round(plain[p][0], 2) for p in ps if p != 100] == [0.81, 0.62, 1.33, 1.61, 0.57, 0.25]
    assert round(plain[100][0]) == 127 and round(plain[100][1]) == 42
    assert round(plain[50][1], 1) == 2.4 and round(plain[1000][1], 1) == 0.7
    assert [round(ridge[p], 2) for p in ps] == [0.80, 0.42, 0.41, 0.46, 0.42, 0.37, 0.24]
    assert ridge[1000] < 0.6 * ridge[50] and plain[1000][0] < 0.5 * plain[50][0]  # a real gain from width


def test_q11():
    pos = np.array([[1.0, 2], [3, 0.5], [4, 4]])
    x, y = np.vstack([pos, -pos]), np.r_[np.ones(3), -np.ones(3)]
    mm = np.array([0.6, 0.8])
    assert np.allclose(pos @ mm, [2.2, 2.2, 5.6])
    th = np.linspace(0, math.pi / 2, 200_001)
    dirs = np.c_[np.cos(th), np.sin(th)]
    assert np.allclose(dirs[(pos @ dirs.T).min(0).argmax()], mm, atol=1e-4)
    start = (y[:, None] * x).sum(0)
    assert np.allclose(start, [16, 13]) and round(math.degrees(math.acos(start @ mm / np.linalg.norm(start)))) == 14
    w, out = np.zeros(2), {}
    for t in range(1, 100_001):
        m = y * (x @ w)
        w = w + 0.5 * (x * (y / (1 + np.exp(m)))[:, None]).mean(0)
        if t in (10, 1000, 100_000):
            u = w / np.linalg.norm(w)
            loss = np.mean(np.log1p(np.exp(-y * (x @ w))))
            out[t] = (np.linalg.norm(w), math.degrees(math.acos(u @ mm)), (pos @ u).min(), loss)
    assert [round(out[t][0], 2) for t in (10, 1000, 100_000)] == [1.37, 3.29, 5.37]
    assert [round(out[t][1], 1) for t in (10, 1000, 100_000)] == [13.4, 9.1, 6.5]
    assert [round(out[t][2], 3) for t in (10, 1000, 100_000)] == [2.048, 2.109, 2.141]
    assert [f"{out[t][3]:.1e}" for t in (10, 1000, 100_000)] == ["2.9e-02", "4.1e-04", "4.1e-06"]
    gap = 2.2 - out[100_000][2]
    c = gap * math.log(1e5)
    assert round(gap, 3) == 0.059 and round(c, 2) == 0.68 and 1e13 < math.exp(c / 0.022) < 1e14
    assert round(math.log(10) / 2.2, 2) == 1.05 and round((out[100_000][0] - out[1000][0]) / 2, 2) == 1.04


def ntk_formula(t):
    return (math.sin(t) + 2 * (math.pi - t) * math.cos(t)) / (2 * math.pi)


def test_q12():
    angles = (0, math.pi / 3, math.pi / 2, 2 * math.pi / 3, math.pi)
    assert [round(ntk_formula(t), 3) for t in angles] == [1.0, 0.471, 0.159, -0.029, 0.0]
    g = np.random.default_rng(0)
    w, a = g.standard_normal((200_000, 2)), g.standard_normal(200_000)
    x = np.array([1.0, 0])
    mc = []
    for t in angles:
        xp = np.array([math.cos(t), math.sin(t)])
        h, hp = w @ x, w @ xp
        mc.append((np.maximum(h, 0) * np.maximum(hp, 0)).mean() + (x @ xp) * (a**2 * (h > 0) * (hp > 0)).mean())
    assert [round(v, 3) for v in mc] == [1.002, 0.471, 0.158, -0.030, 0.0]
    assert math.isclose((math.sin(0) + math.pi) / (2 * math.pi), 0.5)


def lazy_run(m, steps=2000):
    g = torch.Generator().manual_seed(0)
    x = torch.nn.functional.normalize(torch.randn(20, 5, generator=g, dtype=D64), dim=1)
    y = torch.sin(3 * x[:, 0])
    w = torch.randn(m, 5, generator=g, dtype=D64).requires_grad_()
    a = torch.randn(m, generator=g, dtype=D64).requires_grad_()
    w0, a0 = w.detach().clone(), a.detach().clone()

    def out():
        return torch.relu(x @ w.T) @ a / math.sqrt(m)

    def kernel():
        rows = []
        for i in range(20):
            gw, ga = torch.autograd.grad(out()[i], [w, a])
            rows.append(torch.cat([gw.flatten(), ga]))
        jac = torch.stack(rows)
        return jac @ jac.T

    k0 = kernel()
    opt = torch.optim.SGD([w, a], lr=1.0)
    for _ in range(steps):
        loss = ((out() - y) ** 2).mean() / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    k1 = kernel()
    moved = math.sqrt((((w - w0) ** 2).sum() + ((a - a0) ** 2).sum()).item() / ((w0**2).sum() + (a0**2).sum()).item())
    return loss.item(), moved, ((k1 - k0).norm() / k0.norm()).item()


def test_q13():
    runs = {m: lazy_run(m) for m in (64, 1024, 16_384)}
    assert all(r[0] < 3e-8 for r in runs.values())
    assert [round(runs[m][1], 3) for m in (64, 1024)] == [0.185, 0.042] and round(runs[16_384][1], 3) == 0.012
    assert [round(runs[m][2], 3) for m in (64, 1024)] == [0.069, 0.011] and round(runs[16_384][2], 4) == 0.0018
    assert 3 < runs[64][1] / runs[1024][1] < 5 and 3 < runs[1024][1] / runs[16_384][1] < 5
    assert 5.5 < runs[64][2] / runs[1024][2] < 7 and 5.5 < runs[1024][2] / runs[16_384][2] < 7


def misspecified_risk(p, n=100, d=200, sig2=0.25):
    inc = p / d
    eff = sig2 + 1 - inc
    if p < n - 1:
        return 1 - inc + eff * p / (n - p - 1)
    return 1 - inc + inc * (1 - n / p) + eff * n / (p - n - 1)


def test_q14():
    assert [round(misspecified_risk(p), 2) for p in (50, 90, 110, 150, 200)] == [1.77, 8.55, 8.28, 1.52, 0.75]
    ps = [p for p in range(1, 201) if abs(p - 100) > 1]
    best = min(ps, key=misspecified_risk)
    small = min(range(1, 98), key=misspecified_risk)
    assert best == 200 and small == 1 and round(misspecified_risk(1), 3) == 1.008 > 1
    assert round(misspecified_risk(120), 2) == 3.92


def test_q15():
    beta = np.ones(200) / math.sqrt(200)
    sims = {}
    for p in (50, 200):
        g = np.random.default_rng(0)
        errs = []
        for _ in range(1500):
            x = g.standard_normal((100, 200))
            y = x @ beta + 0.5 * g.standard_normal(100)
            w = np.zeros(200)
            w[:p] = np.linalg.pinv(x[:, :p]) @ y
            errs.append(((w - beta) ** 2).sum())
        sims[p] = np.mean(errs)
    assert round(sims[50], 3) == 1.759 and round(misspecified_risk(50), 3) == 1.770
    assert round(sims[200], 3) == 0.752 and round(misspecified_risk(200), 3) == 0.753
