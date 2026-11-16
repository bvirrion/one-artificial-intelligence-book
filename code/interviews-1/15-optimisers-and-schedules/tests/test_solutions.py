"""Every number printed in the answers to Book 20, chapter 15 (Optimisers and Schedules): hand-computed steps against torch.optim, and seeded runs."""

import math

import numpy as np
import torch

NONNUMERIC = {}
D = torch.float64
B1, B2 = 0.9, 0.999


def cosine(t, total=100_000, peak=3e-4, floor=3e-5):
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t / total))


def adam_run(grads, lr=1.0, betas=(B1, B2), eps=1e-8, weight_decay=0.0, decoupled=False, w0=0.0):
    w = torch.tensor([w0], dtype=D, requires_grad=True)
    cls = torch.optim.AdamW if decoupled else torch.optim.Adam
    opt = cls([w], lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
    steps = []
    for g in grads:
        before = w.detach().clone()
        w.grad = torch.tensor([g], dtype=D)
        opt.step()
        steps.append((w.detach() - before).item())
    return steps


def test_q1():
    assert round(0.1 * 0.9**10, 3) == 0.035 and round(0.001 * 0.999**10, 5) == 0.00099
    assert round(math.log(0.5) / math.log(0.9), 1) == 6.6 and round(math.log(0.5) / math.log(0.999)) == 693
    w = (1 - 0.9) * 0.9 ** np.arange(10_000)
    assert math.isclose(w.sum(), 1) and math.isclose((w * np.arange(10_000)).sum(), 0.9 / 0.1, rel_tol=1e-9)
    assert round(0.5**0.01, 4) == 0.9931


def test_q2():
    lr = [3e-4 * t / 2000 for t in range(2001)]
    assert math.isclose(lr[500], 7.5e-5) and math.isclose(lr[2000], 3e-4)
    assert abs(sum(lr[1:]) / (3e-4 * 2000) - 0.5) < 1e-3 and math.isclose(3e-4 / 2000, 1.5e-7)


def test_q3():
    assert math.isclose(cosine(50_000), 1.65e-4) and round(cosine(90_000), 7) == 3.66e-5 and math.isclose(cosine(100_000), 3e-5)
    assert cosine(90_000) - 3e-5 < 7e-6 and math.isclose(cosine(0), 3e-4)
    assert math.isclose(cosine(0) - cosine(50_000), cosine(50_000) - cosine(100_000))
    assert round(cosine(0) / cosine(50_000), 1) == 1.8 and round(cosine(50_000) / cosine(100_000), 1) == 5.5


def test_q4():
    t = np.arange(1_000_000) / 1_000_000
    step = np.where(t < 0.5, 1, np.where(t < 0.75, 0.1, 0.01))
    cos = 0.1 + 0.45 * (1 + np.cos(np.pi * t))
    assert math.isclose(step.mean(), 0.5275) and abs(cos.mean() - 0.55) < 1e-6 and round((1 + 0.1 + 0.01) / 3, 2) == 0.37


def test_q5():
    assert 0.1 * 2048 / 256 == 0.8 and 1_280_000 // 2048 == 625 and 90 * 625 == 56_250 and 90 * 1_280_000 // 256 == 450_000
    r = np.random.default_rng(0)
    g = r.normal(1.0, 1.0, (8, 256)).mean(1)
    w_small = -0.1 * g.sum()
    w_big = -0.8 * g.mean()
    assert math.isclose(w_small, w_big)


def test_q6():
    r = np.random.default_rng(0)
    gs = r.standard_normal(200)
    w1 = w2 = 0.0
    v1 = v2 = 0.0
    for g in gs:
        v1 = 0.9 * v1 + g
        w1 -= 0.01 * v1
        v2 = 0.9 * v2 + 0.1 * g
        w2 -= 0.1 * v2
    assert math.isclose(w1, w2, rel_tol=1e-12)
    w = torch.zeros(1, dtype=D, requires_grad=True)
    opt = torch.optim.SGD([w], lr=0.01, momentum=0.9)
    for g in gs:
        w.grad = torch.tensor([g], dtype=D)
        opt.step()
    assert math.isclose(w.item(), w1, rel_tol=1e-12)


def test_q7():
    assert round((1 - 1e-4) ** 100_000 * 1e5, 1) == 4.5 and math.isclose(1 / (1e-3 * 0.1), 1e4)
    steps = adam_run([0.0] * 10, lr=1e-3, weight_decay=0.1, decoupled=True, w0=1.0)
    assert math.isclose(steps[0], -1e-4)


def test_q8():
    def factor(t):
        return (1 - B1**t) / math.sqrt(1 - B2**t)

    assert [round(factor(t), 2) for t in (1, 10, 100, 1000)] == [3.16, 6.53, 3.24, 1.26]
    ts = np.arange(1, 5000)
    f = np.array([factor(t) for t in ts])
    assert ts[f.argmax()] == 12 and round(f.max(), 2) == 6.57 and round(factor(10_000), 5) == 1.00002
    corrected = adam_run([0.5] * 5)
    assert np.allclose(corrected, -1.0, atol=1e-7)


def test_q9():
    steps = adam_run([1.0 if t % 2 == 0 else -1.0 for t in range(6000)])
    assert all(abs(abs(s) - 0.1 / 1.9) < 1e-3 for s in steps[-10:]) and round(0.1 / 1.9, 3) == 0.053
    assert round(0.01 / 1.99, 3) == 0.005


def test_q10():
    assert math.isclose(1e-3 * 0.01 * 1, 1e-5)
    assert math.isclose(1e-3 * 0.01 / math.sqrt(100), 1e-6) and math.isclose(1e-3 * 0.01 / math.sqrt(1e-6), 1e-2)
    d = adam_run([0.0], lr=1e-3, weight_decay=0.01, decoupled=True, w0=1.0)
    assert math.isclose(d[0], -1e-5)
    l2 = adam_run([0.0], lr=1e-3, weight_decay=0.01, decoupled=False, w0=1.0)
    assert math.isclose(l2[0], -1e-3, rel_tol=1e-5)


def test_q11():
    m = 0.9 * 1 + 0.1 * 1000
    v = 0.999 * 1 + 0.001 * 1e6
    assert round(m, 1) == 100.9 and round(m / math.sqrt(v), 2) == 3.19 and round(0.1 / math.sqrt(0.001), 2) == 3.16
    steps = adam_run([1.0] * 30_000 + [1000.0, 1.0])
    assert round(-steps[-2], 2) == 3.19 and round(-steps[-1], 1) == 2.9
    assert round(math.sqrt(1001), 1) == 31.6
    f = lambda g: (0.9 + 0.1 * g) / math.sqrt(0.999 + 0.001 * g * g)  # noqa: E731
    peak = max(range(1, 100_000), key=f)
    assert peak == 111 and round(f(peak), 2) == 3.29 and f(1000) > 0.1 / math.sqrt(0.001)
    assert round(0.1 / math.sqrt(0.001) / math.sqrt(1 - 0.81 / 0.999), 1) == 7.3


def test_q12():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(1000, dtype=D) * 0.02)
    opt = torch.optim.Adam([w], lr=1e-3)
    before = w.detach().clone()
    w.grad = (torch.rand(1000, dtype=D) + 0.1) * torch.sign(torch.randn(1000, dtype=D)) * 10.0 ** torch.randint(-2, 3, (1000,)).to(D)
    opt.step()
    assert torch.allclose((w.detach() - before).abs(), torch.full((1000,), 1e-3, dtype=D), rtol=1e-4)
    n = 1e9
    assert round(1e-3 * math.sqrt(n), 1) == 31.6 and round(0.02 * math.sqrt(n)) == 632 and 1e-3 / 0.02 == 0.05
    assert round(1e-3 / 2000 * math.sqrt(n), 3) == 0.016


def test_q13():
    t = np.arange(1_000_000) / 1_000_000
    wsd = np.where(t < 0.9, 1.0, (1 - t) / 0.1)
    cos = 0.5 * (1 + np.cos(np.pi * t))
    assert abs(wsd.mean() - 0.95) < 1e-5 and abs(cos.mean() - 0.5) < 1e-6


def test_q14():
    def diff(dtype):
        torch.manual_seed(0)
        x, y = torch.randn(512, 64), torch.randn(512)
        lin = torch.nn.Linear(64, 1).to(dtype)
        x, y = x.to(dtype), y.to(dtype)
        ((lin(x).squeeze(1) - y) ** 2).mean().backward()
        full = lin.weight.grad.clone()
        lin.zero_grad()
        for xb, yb in zip(x.split(64), y.split(64), strict=True):
            (((lin(xb).squeeze(1) - yb) ** 2).mean() / 8).backward()
        return ((full - lin.weight.grad).abs().max() / full.abs().max()).item(), torch.equal(full, lin.weight.grad)

    d32, eq32 = diff(torch.float32)
    d64, eq64 = diff(torch.float64)
    assert 1e-7 < d32 < 1e-6 and 1e-16 < d64 < 1e-15 and not eq32 and not eq64
    assert round(2.0**-24 * 1e8) == 6 and round(2.0**-53 * 1e16, 1) == 1.1


def test_q15():
    beta = 0.9
    va = vb = 0.0
    sa, sb, vas = [], [], []
    for t in range(90):
        eta = 1.0 if t < 30 else 0.1
        va = beta * va + 1.0
        vas.append(va)
        sa.append(eta * va)
        vb = beta * vb + eta * 1.0
        sb.append(vb)
    assert math.isclose(sa[30], 0.1 * vas[30]) and math.isclose(sa[29], vas[29])
    old = sb[29]
    k = next(i for i in range(1, 60) if 0.9**i < 0.1)
    assert k == 22 and round(0.9**22, 3) == 0.098 and sb[31] > 0.5 * old
    # from a steady velocity of 10: the step is 1 + 9 * 0.9^k times its new size
    assert round(1 + 9 * 0.9**22, 2) == 1.89 and next(i for i in range(1, 99) if 9 * 0.9**i < 0.1) == 43
    assert math.isclose(old, 10, rel_tol=0.05) and 1.8 < sb[29 + 22] < 1.9 and sb[29 + 42] > 1.1 > sb[29 + 43]


def test_q16():
    assert round(0.999**1000, 3) == 0.368 and round(0.999**5000, 4) == 0.0067
    assert math.ceil(math.log(0.01) / math.log(0.999)) == 4603
    r = np.random.default_rng(0)
    target = 5.0
    ema = 0.0
    for _ in range(100):
        ema = 0.999 * ema + 0.001 * (target + 0.01 * r.standard_normal())
    assert abs(ema / (1 - 0.999**100) - target) < 0.01
    assert [round((1 + t) / (10 + t), 2) for t in (0, 1, 10)] == [0.1, 0.18, 0.55]


def test_q17():
    for lr, want in [(0.1, 0.0), (0.2, 1.0), (0.15, 0.5**50)]:
        w = 1.0
        for _ in range(50):
            w -= lr * 10 * w
        assert math.isclose(abs(w), want, abs_tol=1e-12)
    w = 1.0
    for _ in range(50):
        w -= 0.8 * 10 * w
    assert round(math.log10(abs(w))) == 42 and 2 / 10 == 0.2


def test_q18():
    steps = adam_run([3.0, -0.001, 250.0, -7.0], lr=0.01, betas=(0.0, 0.0), eps=0.0)
    assert np.allclose(steps, [-0.01, 0.01, -0.01, 0.01])
    assert math.isclose(2 * 0.55 - 1, 0.1)


def test_q19():
    beta = 0.9
    for eh, stable in [(0.5, True), (3.7, True), (3.9, False), (1.9, True), (2.5, True)]:
        roots = np.roots([1, -(1 + beta - eh), beta])
        assert (np.abs(roots).max() < 1) == stable
    assert 2 * (1 + beta) == 3.8
    roots = np.roots([1, -(1 + beta - 1.0), beta])
    assert np.allclose(np.abs(roots), math.sqrt(beta)) and round(math.sqrt(0.9), 2) == 0.95
    assert round(3.8 / (1 - beta)) == 38


def test_q20():
    trace, g2 = 100.0, 0.1
    bnoise = trace / g2
    assert bnoise == 1000
    r = np.random.default_rng(0)
    d = 50
    grad = np.full(d, math.sqrt(g2 / d))
    for b in (100, 1000, 10_000):
        eps = g2 / (g2 + trace / b)
        noise = r.standard_normal((100_000, d)) * math.sqrt(trace / d / b)
        g = grad + noise
        dl = -eps * g @ grad + 0.5 * eps**2 * (g**2).sum(1)
        want = -(g2 / 2) / (1 + bnoise / b)
        assert abs(dl.mean() / want - 1) < 0.01
    assert math.isclose(1 / (1 + bnoise / 100), 1 / 11) and math.isclose(1 / (1 + bnoise / 10_000), 10 / 11)


def test_q21():
    def path(b1, b2, k):
        return (1 - b1) / math.sqrt(1 - b2) * (b1 / math.sqrt(b2)) ** k

    assert round(path(0.9, 0.999, 0), 2) == 3.16 and round(0.9 / math.sqrt(0.999), 3) == 0.900
    assert round(sum(path(0.9, 0.999, k) for k in range(5000))) == 32
    assert round(path(0.99, 0.95, 0), 3) == 0.045 and round(0.99 / math.sqrt(0.95), 4) == 1.0157
    assert path(0.99, 0.95, 300) > 4
    steps = adam_run([1.0] + [0.0] * 300, betas=(0.99, 0.95), eps=1e-30)
    raw = [path(0.99, 0.95, k) for k in range(301)]
    corr = [(1 - 0.99 ** (k + 1)) / math.sqrt(1 - 0.95 ** (k + 1)) for k in range(301)]
    assert np.allclose(-np.array(steps), np.array(raw) / np.array(corr), rtol=1e-6)


def test_q22():
    h = np.array([1.0, 1e4])

    def gd(lr):
        w = np.array([1.0, 1.0])
        for k in range(1, 200_000):
            w = w - lr * h * w
            if np.abs(w).max() < 1e-3:
                return k

    def adam(lr):
        w, m, v = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)
        for t in range(1, 200_000):
            g = h * w
            m, v = B1 * m + (1 - B1) * g, B2 * v + (1 - B2) * g * g
            w = w - lr * (m / (1 - B1**t)) / (np.sqrt(v / (1 - B2**t)) + 1e-8)
            if np.abs(w).max() < 1e-3:
                return t

    assert gd(1.9e-4) == 36_354 and gd(1e-4) == 69_075 and adam(0.01) == 269
    assert math.ceil(math.log(1e-3) / math.log(0.9)) == 66


def test_q23():
    eta, lam, d = 1e-3, 0.1, 4096
    assert math.isclose(eta * d / (2 * lam), 20.48) and round(math.sqrt(20.48), 2) == 4.53
    assert round(math.sqrt(2 * eta * lam), 4) == 0.0141 and round(1 / (2 * eta * lam)) == 5000
    r = np.random.default_rng(0)
    w = r.standard_normal(d) * 0.01
    for _ in range(40_000):
        u = np.sign(r.standard_normal(d))
        u -= (u @ w) / (w @ w) * w
        u *= eta * math.sqrt(d) / np.linalg.norm(u)
        w = (1 - eta * lam) * w + u
    assert round(np.linalg.norm(w), 2) == 4.52 and abs(np.linalg.norm(w) - math.sqrt(20.48)) < 0.01
    assert round(math.sqrt(2 * eta * 0.01), 4) == 0.0045


def test_q24():
    g = np.float16(1e-4)
    assert np.float16(g * g) == 0 and np.float16(1e-8) == 0 and g != 0
    assert np.float16(2.0**-24) == 2.0**-24 and round(2.0**-24 * 1e8) == 6
    with np.errstate(divide="ignore"):
        assert np.isinf(g / (np.sqrt(np.float16(g * g)) + np.float16(1e-8)))
    assert np.float16(np.float16(2e-4) ** 2) > 0 and np.float16(np.float16(1.7e-4) ** 2) == 0
    assert torch.tensor(1e-8, dtype=torch.bfloat16).item() > 0


def test_q25():
    for mu, sigma, b, want in [(0.1, 1.0, 1, 0.0995), (1.0, 0.1, 1, 0.995), (0.1, 1.0, 100, 0.707)]:
        assert round(mu / math.sqrt(mu**2 + sigma**2 / b), 4 if want != 0.707 else 3) == want
    r = np.random.default_rng(0)
    steps = adam_run(list(r.normal(0.1, 1.0, 20_000)), lr=1.0)
    assert abs(-np.mean(steps[5000:]) - 0.0995) < 0.01
    for k in (4, 16):
        mu, sigma = 0.01, 1.0
        small = mu * math.sqrt(1) / sigma
        big = mu * math.sqrt(k) / sigma
        assert math.isclose(k * small / big, math.sqrt(k))
