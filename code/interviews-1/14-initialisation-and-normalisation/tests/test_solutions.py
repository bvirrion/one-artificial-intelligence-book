"""Every number printed in the answers to Book 20, chapter 14 (Initialisation and Normalisation): exact values, then seeded networks."""

import math

import numpy as np
import torch
from scipy import stats
from scipy.special import digamma

NONNUMERIC = {}
D = torch.float64


def test_q1():
    r = np.random.default_rng(0)
    x, w = r.standard_normal((20_000, 512)), r.normal(0, 0.1, (512, 64))
    assert abs((x @ w).var() - 5.12) < 0.1
    assert round(1 / math.sqrt(512), 4) == 0.0442 and round(5.12**10 / 1e7, 1) == 1.2 and round(math.sqrt(5.12**10), -2) == 3500
    assert round(1 / math.sqrt(4096), 4) == 0.0156


def test_q2():
    assert round(math.sqrt(2 / 256), 4) == 0.0884 and round(math.sqrt(6 / 256), 3) == 0.153
    w = torch.empty(256, 256)
    torch.nn.init.kaiming_uniform_(w, nonlinearity="relu")
    assert w.abs().max().item() <= math.sqrt(6 / 256) + 1e-7
    assert round(2 / (1 + 0.2**2), 2) == 1.92


def test_q3():
    v = 2 / 400
    assert v == 0.005 and round(math.sqrt(v), 4) == 0.0707 and round(math.sqrt(6 / 400), 3) == 0.122
    assert round((1 / 300 + 1 / 100) / 2, 4) == 0.0067


def test_q4():
    bn = torch.nn.BatchNorm1d(1, eps=1e-12).double()
    with torch.no_grad():
        bn.weight.fill_(2.0)
        bn.bias.fill_(1.0)
    out = bn(torch.tensor([[2.0], [4], [6], [8]], dtype=D)).detach().ravel()
    assert torch.allclose(out, torch.tensor([-1.683, 0.106, 1.894, 3.683], dtype=D), atol=5e-4)
    assert math.isclose(bn.running_var.item(), 0.9 + 0.1 * 20 / 3)
    out5 = bn(torch.tensor([[2.0], [4], [6], [8], [5]], dtype=D)).detach().ravel()
    assert math.isclose(out5[4].item(), 1.0, abs_tol=1e-12)


def test_q5():
    x = torch.tensor([3.0, -1, 1, 1], dtype=D)
    ln = torch.nn.functional.layer_norm(x, (4,), eps=0.0)
    rms = torch.nn.functional.rms_norm(x, (4,), eps=0.0)
    assert torch.allclose(ln, torch.tensor([math.sqrt(2), -math.sqrt(2), 0, 0], dtype=D))
    assert torch.allclose(rms, x / math.sqrt(3)) and round(1 / math.sqrt(3), 3) == 0.577
    assert sum(p.numel() for p in torch.nn.LayerNorm(4096).parameters()) == 8192
    assert sum(p.numel() for p in torch.nn.RMSNorm(4096).parameters()) == 4096 and 65 * 4096 == 266_240


def test_q6():
    m = 0.0
    for _ in range(10):
        m = 0.9 * m + 0.1 * 5
    assert round(m, 2) == 3.26 and math.ceil(math.log(0.01) / math.log(0.9)) == 44
    assert math.ceil(math.log(0.05) / math.log(0.9)) == 29


def test_q7():
    r = np.random.default_rng(0)
    s = r.standard_normal((20_000, 101)).sum(1)
    assert abs(s.var() / 101 - 1) < 0.03 and round(math.sqrt(101), 2) == 10.05 and round(math.sqrt(2), 2) == 1.41


def deep_relu(std, layers=20, n=512, batch=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, n, generator=g, dtype=D)
    for _ in range(layers):
        x = torch.relu(x @ (torch.randn(n, n, generator=g, dtype=D) * std).T)
    return (x**2).mean().item()


def test_q8():
    assert round(deep_relu(1 / math.sqrt(512)) * 1e6, 1) == 1.3 and round(2**-20 * 1e6, 2) == 0.95
    assert round(deep_relu(math.sqrt(2 / 512)), 2) == 1.32 and round(2**-10, 4) == 0.001
    # per example, the weight gradients are the same size at every layer; only the activation gradients decay
    g = torch.Generator().manual_seed(0)
    ws = [(torch.randn(512, 512, generator=g, dtype=D) / math.sqrt(512)).requires_grad_() for _ in range(20)]
    h, acts = torch.randn(1, 512, generator=g, dtype=D), []
    for w in ws:
        h = torch.relu(h @ w.T)
        h.retain_grad()
        acts.append(h)
    (h @ torch.randn(512, generator=g, dtype=D)).sum().backward()
    wg = [w.grad.pow(2).mean().item() for w in ws]
    ag = [a.grad.pow(2).mean().item() for a in acts]
    assert 0.5 < wg[0] / wg[-1] < 2 and 1e-7 < ag[0] / ag[-1] < 1e-5


def test_q9():
    assert 512 / 1280 == 0.4 and 2048 / 1280 == 1.6 and round(0.4 * 1.6, 2) == 0.64
    assert round(1 / 512, 5) == 0.00195 and round(1 / 2048, 5) == 0.00049


def test_q10():
    bn = torch.nn.BatchNorm1d(3, eps=1e-12).double()
    out = bn(torch.tensor([[0.3, 10.0, -2.0], [0.1, 50.0, 7.0]], dtype=D)).detach()
    assert torch.allclose(out.abs(), torch.ones_like(out), atol=1e-9) and (out[0].sign() == torch.tensor([1.0, -1, -1], dtype=D)).all()
    out3 = bn(torch.tensor([[0.0], [1.0], [5.0]], dtype=D).expand(3, 3).contiguous()).detach()
    assert torch.allclose(out3.mean(0), torch.zeros(3, dtype=D), atol=1e-12)


def test_q11():
    import pytest

    bn = torch.nn.BatchNorm1d(4)
    bn.train()
    with pytest.raises(ValueError, match="Expected more than 1 value per channel when training"):
        bn(torch.randn(1, 4))
    x = torch.randn(1, 4, dtype=D)
    beta = torch.tensor([0.5, -1.0, 2.0, 0.0], dtype=D)
    manual = (x - x.mean(0)) / torch.sqrt(x.var(0, unbiased=False) + 1e-5) + beta
    assert torch.allclose(manual, beta.expand_as(manual))
    bn2 = torch.nn.BatchNorm2d(3).double()
    bn2.train()
    img = torch.randn(1, 3, 8, 8, dtype=D)
    assert torch.allclose(bn2(img), torch.nn.functional.instance_norm(img), atol=1e-10)
    bn2.eval()
    assert not torch.allclose(bn2(img), torch.nn.functional.instance_norm(img), atol=1e-3)


def test_q12():
    x = torch.tensor([3.0, -1, 1, 1], dtype=D)

    def ln(v):
        return torch.nn.functional.layer_norm(v, (4,), eps=0.0)

    def rms(v):
        return torch.nn.functional.rms_norm(v, (4,), eps=0.0)

    assert torch.allclose(ln(3 * x), ln(x)) and torch.allclose(ln(x + 5), ln(x)) and torch.allclose(ln(-x), -ln(x))
    assert torch.allclose(rms(3 * x), rms(x)) and torch.allclose(rms(-x), -rms(x))
    assert round(math.sqrt(38), 2) == 6.16
    assert torch.allclose(rms(x + 5), torch.tensor([1.30, 0.65, 0.97, 0.97], dtype=D), atol=5e-3)
    assert torch.allclose(torch.nn.functional.layer_norm(torch.full((4,), 2.0, dtype=D), (4,)), torch.zeros(4, dtype=D))


def test_q13():
    assert 2 * 32 * 32 == 2048 and 8 * 32 * 32 == 8192 and 256 * 32 * 32 == 262_144 and 32 * 1024 == 32_768
    x = torch.randn(2, 256, 32, 32, dtype=D)
    y = x.clone()
    y[1] = y[1] * 5 + 3
    gn = torch.nn.functional.group_norm
    assert torch.allclose(gn(x, 32)[0], gn(y, 32)[0])
    bn = torch.nn.functional.batch_norm
    assert not torch.allclose(bn(x, None, None, training=True)[0], bn(y, None, None, training=True)[0])


def test_q14():
    mean = 0.7 * 2
    var = 0.7 * (1 + 4) - mean**2
    assert math.isclose(mean, 1.4) and math.isclose(var, 1.54) and round(math.sqrt(var), 3) == 1.241
    assert round((2 - mean) / math.sqrt(var), 2) == 0.48 and round(1 / math.sqrt(var), 2) == 0.81
    r = np.random.default_rng(0)
    v = np.where(r.random(1_000_000) < 0.7, r.normal(2, 1, 1_000_000), 0.0)
    assert abs(v.mean() - 1.4) < 0.005 and abs(v.var() - 1.54) < 0.01
    assert 0.5 * 5 - 1 == 1.5


def test_q15():
    r = np.random.default_rng(0)
    x = r.normal(2, 2, 100_000)
    assert abs(x.mean() - 2) < 0.02 and abs(x.std() - 2) < 0.02
    z = (x - x.mean()) / x.std()
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12


def test_q16():
    assert round(1 / math.sqrt(8), 2) == 0.35 and 1 / math.sqrt(64) == 0.125
    torch.manual_seed(0)
    x = torch.randn(64, 3, dtype=D)
    lin = torch.nn.Linear(3, 3).double()

    def loss(xb):
        return torch.nn.functional.batch_norm(lin(xb), None, None, training=True).pow(3).sum() / 64

    loss(x).backward()
    full = lin.weight.grad.clone()
    lin.weight.grad = None
    for xb in x.split(8):
        loss(xb).backward()
    assert not torch.allclose(full, lin.weight.grad, atol=1e-6)


def test_q17():
    torch.manual_seed(0)
    w1 = torch.randn(8, 4, dtype=D, requires_grad=True)
    w2 = torch.zeros(4, 8, dtype=D, requires_grad=True)
    x = torch.randn(16, 4, dtype=D)
    y = torch.randn(16, 4, dtype=D)

    def loss():
        out = x + torch.relu(x @ w1.T) @ w2.T
        return ((out - y) ** 2).mean(), out

    loss_val, out = loss()
    assert torch.equal(out, x)
    loss_val.backward()
    assert (w1.grad == 0).all() and w2.grad.abs().sum() > 0
    with torch.no_grad():
        w1 -= 0.1 * w1.grad
        w2 -= 0.1 * w2.grad
    w1.grad, w2.grad = None, None
    loss()[0].backward()
    assert w1.grad.abs().sum() > 0


def test_q18():
    s = 0.02 * math.sqrt(4096)
    assert s == 1.28 and round(s * s, 2) == 1.64 and round(math.log(50_000), 2) == 10.82
    assert round(math.log(50_000) + s * s / 2, 2) == 11.64
    r = np.random.default_rng(0)
    z = r.normal(0, s, (200, 50_000))
    lse = np.log(np.exp(z).sum(1))
    assert round(lse.mean(), 2) == 11.64 and lse.std() < 0.01 and round(lse.mean() - math.log(50_000), 2) == 0.82
    # the -z_y term has mean 0 but a standard error of 1.28/sqrt(200): it, not Jensen, moved the old 11.57
    assert round(s / math.sqrt(200), 2) == 0.09
    assert round(math.sqrt(0.02 / 4096), 4) == 0.0022


def run_sorted(sorted_batches, seed=0, steps=300):
    g = torch.Generator().manual_seed(seed)
    n = 4000
    y = (torch.rand(n, generator=g) < 0.5).float()
    x = (2 * y - 1 + torch.randn(n, generator=g)).unsqueeze(1)
    bn, lin = torch.nn.BatchNorm1d(1), torch.nn.Linear(1, 1)
    torch.manual_seed(seed)
    lin.reset_parameters()
    opt = torch.optim.SGD(list(bn.parameters()) + list(lin.parameters()), lr=0.1)
    pools = torch.where(y == 0)[0], torch.where(y == 1)[0]
    for s in range(steps):
        if sorted_batches:
            pool = pools[s % 2]
            b = pool[torch.randint(len(pool), (64,), generator=g)]
        else:
            b = torch.randint(n, (64,), generator=g)
        bn.train()
        out = lin(bn(x[b])).squeeze(1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    yt = (torch.rand(n, generator=g) < 0.5).float()
    xt = (2 * yt - 1 + torch.randn(n, generator=g)).unsqueeze(1)
    bn.eval()
    with torch.no_grad():
        acc = ((lin(bn(xt)).squeeze(1) > 0).float() == yt).float().mean().item()
    return acc, bn.running_mean.item(), bn.running_var.item(), lin.weight.item()


def test_q19():
    acc, rm, rv, w = run_sorted(True)
    assert round(acc, 2) == 0.50 and abs(w) < 1e-4 and abs(rm) < 0.1 and abs(rv - 1) < 0.1
    acc, rm, rv, w = run_sorted(False)
    assert round(acc, 3) == 0.832 and abs(rv - 2) < 0.1 and round(stats.norm.cdf(1), 3) == 0.841


def test_q20():
    assert 1 / 25 == 0.04 and round(2**-24 * 1e8) == 6
    r = np.random.default_rng(0)
    n = 200_000
    emb = r.standard_normal(n)
    pre, post = emb.copy(), emb.copy()
    for _ in range(24):
        pre = pre + r.standard_normal(n)
        post = post + r.standard_normal(n)
        post = post / post.std()
    assert abs(np.corrcoef(emb, pre)[0, 1] ** 2 - 1 / 25) < 0.005
    assert np.corrcoef(emb, post)[0, 1] ** 2 < 1e-4


def test_q21():
    torch.manual_seed(0)
    x, y = torch.randn(256, 8, dtype=D), torch.randn(256, dtype=D)
    w = torch.randn(8, 4, dtype=D)

    def at(wv):
        wv = wv.clone().requires_grad_()
        h = x @ wv
        h = (h - h.mean(0)) / h.std(0, unbiased=False)
        loss = ((h.sum(1) - y) ** 2).mean()
        loss.backward()
        return loss.item(), wv.grad

    l1, g1 = at(w)
    l2, g2 = at(2 * w)
    assert math.isclose(l1, l2) and torch.allclose(g1, 2 * g2) and abs((g1 * w).sum().item()) < 1e-12
    step = w - 0.05 * g1
    assert step.norm() > w.norm()
    assert round(math.sqrt(1.01), 3) == 1.005


def test_q22():
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.BatchNorm1d(1))
    m.train()
    with torch.no_grad():
        for _ in range(500):
            m(torch.randn(256, 1))
    assert round(m[1].running_var.item(), 2) == 1.90
    m.eval()
    with torch.no_grad():
        assert round(m(torch.randn(100_000, 1)).std().item(), 2) == 0.73
    m.train()
    with torch.no_grad():
        for _ in range(400):
            m(torch.randn(8192, 1))
    assert abs(m[1].running_var.item() - 2) < 0.05
    assert round(1 / math.sqrt(2), 2) == 0.71 and round(math.sqrt(0.9), 2) == 0.95


def test_q23():
    r = np.random.default_rng(0)
    n = 256
    p, q = np.eye(n), np.eye(n)
    for _ in range(50):
        p = r.standard_normal((n, n)) / math.sqrt(n) @ p
        o, _ = np.linalg.qr(r.standard_normal((n, n)))
        q = o @ q
    sv, svq = np.linalg.svd(p, compute_uv=False), np.linalg.svd(q, compute_uv=False)
    assert round(sv.max()) == 8 and 1e-18 < sv.min() < 1e-17 and 1e-8 < np.median(sv) < 1e-7
    assert np.allclose(svq, 1) and sv.min() < sv.max() * np.finfo(float).eps
    x = r.standard_normal(n)
    assert round(np.linalg.norm(p @ x) / np.linalg.norm(x), 2) == 0.53
    xs = np.random.default_rng(5).standard_normal((n, 2000))
    rat = np.linalg.norm(p @ xs, axis=0) / np.linalg.norm(xs, axis=0)
    assert [round(v, 2) for v in np.quantile(rat, [0.05, 0.5, 0.95])] == [0.52, 0.85, 1.32]
    r, qm, logs = np.random.default_rng(0), np.eye(n), np.zeros(n)
    for _ in range(50):
        qm, rr = np.linalg.qr(r.standard_normal((n, n)) / math.sqrt(n) @ qm)
        logs += np.log10(np.abs(np.diag(rr)))
        np.linalg.qr(r.standard_normal((n, n)))
    lyap = 50 * 0.5 * (math.log(2 / n) + float(digamma(0.5))) / math.log(10)
    assert round(logs.min()) == -74 and abs(logs.min() - lyap) < 1 and -8 < np.median(logs) < -7


def backward_ratio(act, std, layers=20, n=256, batch=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    ws = [torch.randn(n, n, generator=g, dtype=D) * std for _ in range(layers)]
    x = torch.randn(batch, n, generator=g, dtype=D).requires_grad_()
    ro = torch.randn(n, generator=g, dtype=D)
    h, pres = x, []
    for w in ws:
        a = h @ w.T
        a.retain_grad()
        pres.append(a)
        h = act(a)
    (h @ ro).sum().backward()
    d = [(a.grad**2).mean().item() for a in pres]
    return d[0] / d[-1], (h**2).mean().item()


def test_q24():
    assert round(backward_ratio(torch.relu, math.sqrt(2 / 256))[0], 2) == 1.07
    lecun = backward_ratio(torch.relu, 1 / 256**0.5)[0]
    assert round(lecun * 1e6, 1) == 2.0 and round(2**-19 * 1e6, 1) == 1.9
    small, last_ms = backward_ratio(torch.tanh, 1 / 256**0.5)
    assert round(small, 3) == 0.043 and round(last_ms, 3) == 0.025
    assert round(backward_ratio(torch.tanh, 2 / 256**0.5)[0]) == 276
    assert 0.5 / 20 < small < 2 / 20


def test_q25():
    z, w = np.polynomial.hermite_e.hermegauss(200)
    w = w / w.sum()
    q, seen = 1.0, {}
    for layer in range(1, 1001):
        q = float((w * np.tanh(math.sqrt(q) * z) ** 2).sum())
        seen[layer] = q
    assert round(seen[1], 3) == 0.394 and round(seen[10], 4) == 0.0522
    assert round(seen[100], 5) == 0.00507 and round(seen[1000], 6) == 0.000501
    qq = 1e-3
    assert abs((w * np.tanh(math.sqrt(qq) * z) ** 2).sum() - (qq - 2 * qq**2)) < 3 * qq**3 * 6
    chi = {}
    for sw in (1.05, 25 / 9):
        q = 1.0
        for _ in range(5000):
            q = sw * float((w * np.tanh(math.sqrt(q) * z) ** 2).sum())
        chi[sw] = sw * float((w * (1 - np.tanh(math.sqrt(q) * z) ** 2) ** 2).sum())
    assert round(chi[1.05], 4) == 1.0008 and round(chi[25 / 9], 2) == 1.21
