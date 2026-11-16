"""Every number printed in the answers to Book 20, chapter 19 (Self-Supervised Learning): exact contrastive losses and
gradients, counts, and seeded measurements, including a collapse check on a tiny linear siamese encoder."""

import math

import numpy as np
import torch

NONNUMERIC = {}
D64 = torch.float64
SIMS = [0.6, 0.5, 0.1, -0.2]


def row_loss(sims, tau):
    s = torch.tensor(sims, dtype=D64, requires_grad=True)
    loss = torch.nn.functional.cross_entropy((s / tau).unsqueeze(0), torch.tensor([0]))
    loss.backward()
    return loss.item(), s.grad


def erank_from_eigs(ev):
    p = ev / ev.sum()
    return math.exp(-(p * np.log(p)).sum())


def erank(z):
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    return torch.exp(-(p * p.log()).sum()).item()


def test_q1():
    assert round(row_loss(SIMS, 0.1)[0], 3) == 0.318 and round(row_loss(SIMS, 1.0)[0], 3) == 1.085
    assert round(math.log(4), 3) == 1.386 and math.isclose(row_loss([0.3] * 4, 0.1)[0], math.log(4))
    loss, _ = row_loss([0.6, 0.3, 0.1, -0.2], 0.1)
    assert round(math.exp(-loss), 3) == 0.946 and round(loss, 3) == 0.055


def test_q2():
    n = 2 * 256
    assert n - 2 == 510 and n * (n - 1) == 261_632 and round(math.log(511), 2) == 6.24
    z = torch.zeros(n, 16, dtype=D64)
    logits = (z @ z.T).masked_fill(torch.eye(n, dtype=torch.bool), -math.inf)
    target = torch.arange(n) ^ 1
    assert math.isclose(torch.nn.functional.cross_entropy(logits, target).item(), math.log(511))
    assert round(math.log(8191), 2) == 9.01
    assert 64 - 2 == 62 and 8 * 64 * 63 == 32_256 and round(math.log(63), 2) == 4.14


def test_q3():
    assert round(65_536 * 128 * 4 / 1e6, 1) == 33.6 and 65_536 * 128 * 4 == 32 * 2**20
    assert round(256 * 65_537 / 1e7, 1) == 1.7 and 65_536 // 256 == 256 and 65_536 // 64 == 1024


def test_q4():
    patches = (224 // 16) ** 2
    assert patches == 196 and patches // 4 == 49 and (49 / 196) ** 2 == 1 / 16 and round(0.15 * 512) == 77
    assert (256 // 16) ** 2 == 256 and 256 // 4 == 64


def test_q5():
    g = torch.Generator().manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(100_000, 128, generator=g, dtype=D64), dim=1)
    v = torch.nn.functional.normalize(torch.randn(100_000, 128, generator=g, dtype=D64), dim=1)
    c = (u * v).sum(1)
    assert abs(c.mean().item()) < 1e-3 and round(c.std().item(), 3) == 0.088 and round(3 / math.sqrt(128), 3) == 0.265
    assert round(100 * (c > 0.27).double().mean().item(), 2) == 0.09 and 1 / math.sqrt(1024) == 1 / 32


def test_q6():
    _, g01 = row_loss(SIMS, 0.1)
    _, g1 = row_loss(SIMS, 1.0)
    assert [round(x, 3) for x in g01.tolist()] == [-2.727, 2.676, 0.049, 0.002]
    assert [round(x, 3) for x in g1.tolist()] == [-0.662, 0.306, 0.205, 0.152]
    assert round(g01[1].item() / g01[1:].sum().item(), 2) == 0.98 and round(g1[1].item() / g1[1:].sum().item(), 2) == 0.46
    assert abs(g01.sum().item()) < 1e-12
    _, gsolved = row_loss([1.0, -1.0, -1.0, -1.0], 0.01)
    assert gsolved.abs().max().item() < 1e-50


def test_q7():
    big, small = 2 * 4095, 2 * 255
    # the two views of an image share its class: the count is twice a binomial over the other images
    assert round(big / 1000, 1) == 8.2 and round(1 - 0.999 ** (big // 2), 3) == 0.983
    assert round(small / 1000, 2) == 0.51 and round(1 - 0.999 ** (small // 2), 2) == 0.23 and round(big / 10) == 819
    assert round(0.999 ** (big // 2), 3) == 0.017 and round(math.exp(-4.1), 3) == 0.017
    r = np.random.default_rng(0)
    cls = r.integers(0, 1000, (20_000, 4095), dtype=np.int16)
    none = ((cls == 0).sum(1) == 0).mean()
    assert abs(none - 0.999**4095) < 0.003 and abs(2 * (cls == 0).sum(1).mean() - 8.19) < 0.05


def test_q8():
    std = np.array([1.2, 0.5, 0.0])
    assert np.maximum(0, 1 - std).mean() == 0.5
    v = torch.tensor(0.0, dtype=D64, requires_grad=True)
    s = torch.sqrt(v + 1e-4)
    s.backward()
    assert round(s.item(), 6) == 0.01 and round(v.grad.item(), 6) == 50
    z = torch.full((8,), 3.0, dtype=D64, requires_grad=True)
    torch.relu(1 - torch.sqrt(z.var() + 1e-4)).backward()
    assert torch.all(z.grad == 0)
    w = torch.tensor([3.0, 3.0, 3.0, 3.001], dtype=D64, requires_grad=True)
    torch.relu(1 - torch.sqrt(w.var() + 1e-4)).backward()
    assert w.grad.abs().min().item() > 0


def test_q9():
    ev = np.array([4.0] * 4 + [0.001] * 124)
    p = ev / ev.sum()
    assert round(ev.sum(), 3) == 16.124 and round(p[0], 3) == 0.248 and round(-(p * np.log(p)).sum(), 3) == 1.458
    assert round(erank_from_eigs(ev), 2) == 4.30 and round(ev.sum() ** 2 / (ev**2).sum(), 2) == 4.06
    assert round(100 * 16 / ev.sum(), 1) == 99.2 and round(erank_from_eigs(np.ones(128))) == 128


def test_q10():
    rows = {t: (round(math.log(2) / -math.log(t)), round(1 / (1 - t))) for t in (0.996, 0.99, 0.9999)}
    assert rows == {0.996: (173, 250), 0.99: (69, 100), 0.9999: (6931, 10_000)}
    xi, decay = 0.0, 0.996
    for _ in range(173):
        xi = decay * xi + (1 - decay) * 1.0
    assert abs((1 - xi) - 0.5) < 0.002


def test_q11():
    picked = 0.15 * 512
    assert round(picked, 1) == 76.8 and round(0.8 * picked, 1) == 61.4 and round(0.1 * picked, 1) == 7.7
    assert round(0.15 * 0.8, 3) == 0.12 and round(0.15 * 0.1, 3) == 0.015


def siamese(var_w, cov_w, steps=3000, lr=0.02, seed=0):
    g = torch.Generator().manual_seed(seed)
    scales = torch.linspace(2, 0.5, 16, dtype=D64)
    w = (torch.randn(8, 16, generator=g, dtype=D64) / 4).requires_grad_()
    opt = torch.optim.SGD([w], lr=lr)
    for _ in range(steps):
        x = torch.randn(256, 16, generator=g, dtype=D64) * scales
        z1 = (x + 0.5 * torch.randn(256, 16, generator=g, dtype=D64)) @ w.T
        z2 = (x + 0.5 * torch.randn(256, 16, generator=g, dtype=D64)) @ w.T
        inv = ((z1 - z2) ** 2).sum(1).mean()
        loss = inv
        for z in (z1, z2):
            loss = loss + var_w * torch.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()
            c = torch.cov(z.T)
            loss = loss + cov_w * ((c - torch.diag(torch.diag(c))) ** 2).sum() / 8
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = torch.randn(4096, 16, generator=g, dtype=D64) * scales
    with torch.no_grad():
        z = x @ w.T
    return z.std(0), erank(z) if z.abs().max() > 0 else 0.0, inv.item()


def test_q12():
    std0, _, inv0 = siamese(0, 0)
    assert std0.max().item() < 1e-10 and inv0 < 1e-10
    std1, rank1, inv1 = siamese(25, 0)
    assert round(std1.min().item(), 2) == 1.01 and round(std1.max().item(), 2) == 1.34 and round(rank1, 1) == 2.1
    std2, rank2, inv2 = siamese(25, 1)
    assert round(std2.min().item(), 2) == 0.97 and round(std2.max().item(), 2) == 1.13 and round(rank2, 2) == 7.98
    assert round(inv1, 2) == 1.01 and round(inv2, 2) == 1.60


def uniformity(z):
    d2 = torch.cdist(z, z) ** 2
    off = ~torch.eye(len(z), dtype=torch.bool)
    return torch.log(torch.exp(-2 * d2[off]).mean()).item()


def test_q13():
    g = torch.Generator().manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(2000, 128, generator=g, dtype=D64), dim=1)
    assert round(uniformity(u), 2) == -3.94 and round(-4 + 8 / 128, 2) == -3.94
    assert uniformity(u[:1].repeat(50, 1)) == 0.0
    two = torch.cat([u[:1].repeat(500, 1), -u[:1].repeat(500, 1)])
    assert round(uniformity(two), 2) == -0.69 and round(math.log(0.5 + 0.5 * math.exp(-8)), 2) == -0.69
    eight = torch.eye(128, dtype=D64)[:8].repeat_interleave(125, 0)
    assert round(uniformity(eight), 2) == -1.96 and round(math.log(1 / 8 + 7 / 8 * math.exp(-4)), 2) == -1.96
    assert round(math.log(0.01 + 0.99 * math.exp(-4)), 2) == -3.57
    assert math.isclose(uniformity(u[torch.randperm(2000, generator=g)]), uniformity(u), rel_tol=1e-9)


def test_q14():
    big, small = 8192 * 8191, 128 * 127
    assert big == 67_100_672 and small == 16_256
    assert round(0.005 * big * 1e-4, 1) == 33.6 and round(0.005 * small * 1e-4, 4) == 0.0081
    assert round(1 / math.sqrt(2048), 3) == 0.022 and round(0.005 * big / 2048) == 164
    assert f"{0.005 * 128 / 8192:.1e}" == "7.8e-05"
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(2048, 64, generator=g, dtype=D64), torch.randn(2048, 64, generator=g, dtype=D64)
    a, b = (a - a.mean(0)) / a.std(0), (b - b.mean(0)) / b.std(0)
    c = a.T @ b / 2047
    off = c[~torch.eye(64, dtype=torch.bool)]
    assert abs((off**2).mean().item() * 2048 - 1) < 0.1


def test_q15():
    a, b = math.log(511), math.log(8191)
    assert round(a, 2) == 6.24 and round(b, 2) == 9.01
    assert round(a - 2.1, 2) == 4.14 and round(b - 3.9, 2) == 5.11 and round(b - (a - 2.1), 2) == 4.87
