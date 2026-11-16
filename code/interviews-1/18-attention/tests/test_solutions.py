"""Every number printed in the answers to Book 20, chapter 18 (Attention): shapes and counts checked against torch,
exact sums, low-precision behaviour asserted, and seeded measurements."""

import math

import numpy as np
import torch
from scipy.optimize import brentq

NONNUMERIC = {}
D64 = torch.float64


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def entropy(p):
    return -(p * p.clamp_min(1e-300).log()).sum(-1)


def random_qk(d, t, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(t, d, generator=g, dtype=D64), torch.randn(t, d, generator=g, dtype=D64)


def test_q1():
    w = softmax(np.array([1.0, 0, -1]))
    assert np.allclose(w.round(3), [0.665, 0.245, 0.090]) and round(w @ [10, 20, 30], 2) == 14.25
    w10 = softmax(np.array([10.0, 0, -10]))
    assert round(w10[0], 5) == 0.99995 and f"{w10[2]:.0e}" == "2e-09"


def test_q2():
    out = {}
    for b in (0.25, 1, 4):
        p = softmax(b * np.array([3.0, 1, 0, 0]))
        out[b] = (p.max(), -(p * np.log(p)).sum())
    assert round(out[0.25][0], 3) == 0.392 and round(out[0.25][1], 2) == 1.33 and round(math.log(4), 3) == 1.386
    assert round(out[1][0], 3) == 0.810 and round(out[1][1], 3) == 0.672
    assert round(out[4][0], 4) == 0.9997 and round(out[4][1], 4) == 0.0032
    beta = brentq(lambda b: math.exp(3 * b) - math.exp(b) - 2, 0, 2)
    assert round(beta, 2) == 0.42 and math.isclose(softmax(beta * np.array([3.0, 1, 0, 0])).max(), 0.5)


def test_q3():
    sd = math.sqrt(128) / 128
    assert round(sd, 3) == 0.088 and round(sd**2 / 2, 4) == 0.0039 and round(math.sqrt(1 / sd), 1) == 3.4
    q, k = random_qk(128, 512)
    p = torch.softmax(q @ k.T / 128, -1)
    kl = math.log(512) - entropy(p).mean().item()
    assert round(kl, 4) == 0.0039


def test_q4():
    x = torch.zeros(8, 1024, 768)
    q = x.view(8, 1024, 12, 64).transpose(1, 2)
    scores = q @ q.transpose(-1, -2)
    assert tuple(q.shape) == (8, 12, 1024, 64) and tuple(scores.shape) == (8, 12, 1024, 1024)
    assert scores.numel() == 100_663_296 and round(scores.numel() * 4 / 1e6) == 403


def test_q5():
    for heads in (1, 12):
        assert sum(p.numel() for p in torch.nn.MultiheadAttention(768, heads).parameters()) == 2_362_368
    assert 4 * 768**2 == 2_359_296 and 2 * 768 * 3072 == 4_718_592


def test_q6():
    assert int(torch.tril(torch.ones(6, 6)).sum()) == 21
    assert round(4097 / (2 * 4096), 6) == 0.500122
    assert 32 * 33 // 2 == 528 and round(100 * 528 / 1024, 1) == 51.6 and round(100 * 2080 / 4096, 1) == 50.8


def test_q7():
    useful = 100**2 + 300**2 + 1000**2
    assert useful == 1_100_000 and round(100 * useful / 3e6, 1) == 36.7 and round(100 * (1 - 1400 / 3000), 1) == 53.3


def test_q8():
    per_token = 2 * 24 * 16 * 64 * 2
    assert per_token == 98_304 == 96 * 1024
    seq = per_token * 2048
    assert seq == 192 * 2**20 and round(seq / 1e6) == 201 and round(32 * seq / 1e9, 1) == 6.4
    assert round(12 * 24 * 1024**2 / 1e6) == 302 and per_token // 16 == 6 * 1024


def test_q9():
    d = 4096
    assert [round(t / (t + 2 * d), 2) for t in (2048, 8192, 32768)] == [0.2, 0.5, 0.8]
    assert 6 * d == 24_576


def test_q10():
    x = torch.tensor([1000.0, 999, 998])
    naive = torch.exp(x) / torch.exp(x).sum()
    assert torch.isinf(torch.exp(x)).all() and torch.isnan(naive).all()
    assert torch.allclose(torch.softmax(x, 0), torch.tensor([0.6652, 0.2447, 0.0900]), atol=1e-4)
    assert torch.finfo(torch.float16).max == 65504 and round(math.log(65504), 2) == 11.09
    assert torch.exp(torch.tensor(11.0, dtype=torch.float16)).item() == 59872 and round(math.exp(11)) == 59874
    assert torch.isinf(torch.exp(torch.tensor(12.0, dtype=torch.float16)))
    assert round(math.log(torch.finfo(torch.float32).max), 1) == 88.7
    assert torch.allclose(torch.softmax(x, 0), torch.softmax(x - 1000, 0))


def test_q11():
    assert torch.isnan(torch.softmax(torch.full((4,), -math.inf), 0)).all()
    assert torch.allclose(torch.softmax(torch.full((4,), -1e9), 0), torch.full((4,), 0.25))
    assert torch.isinf(torch.tensor(-1e9, dtype=torch.float16)) and torch.finfo(torch.float16).min == -65504


def test_q12():
    mha, gqa = 4 * 4096**2, 2 * 4096**2 + 2 * 4096 * 1024
    assert (mha, gqa) == (67_108_864, 41_943_040) and 1 - gqa / mha == 0.375
    assert round((2 * 4096**2 + 2 * 4096 * 128) / 1e7, 2) == 3.46


def test_q13():
    n = 1000
    assert sum(range(1, n + 1)) == 500_500 and 500_500 / n == 500.5
    assert round(sum(1000 + k for k in range(1, 1001)) / 1e6, 1) == 1.5
    assert round(sum(1000 + k for k in range(1, 1001)) / 2000) == 750


def test_q14():
    torch.manual_seed(0)
    att = torch.nn.MultiheadAttention(16, 2, batch_first=True).double()
    emb = torch.randn(2, 16, dtype=D64)
    x = emb[[0, 1, 0]].unsqueeze(0)
    out, _ = att(x, x, x)
    assert torch.allclose(out[0, 0], out[0, 2]) and not torch.allclose(out[0, 0], out[0, 1])
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    causal, _ = att(x, x, x, attn_mask=mask)
    assert not torch.allclose(causal[0, 0], causal[0, 2])


def test_q15():
    theta = 10000 ** (-np.arange(0, 128, 2) / 128)
    wl = 2 * np.pi / theta
    assert round(wl[0], 1) == 6.3 and round(wl[-1], -2) == 54_400 and (wl > 4096).sum() == 18 and wl[46] > 4096 > wl[45]
    assert round(math.cos(1.0), 3) == 0.540 and round(math.cos(3.1), 3) == -0.999 and round(wl[32]) == 628


def test_q16():
    q, k = random_qk(64, 256)
    res = {}
    for name, s in [("scaled", 8.0), ("none", 1.0), ("width", 64.0)]:
        p = torch.softmax(q @ k.T / s, -1)
        top = p.max(-1).values
        res[name] = (entropy(p).mean().item(), top.mean().item(), (top > 0.9).double().mean().item())
    assert round(res["scaled"][0], 2) == 5.04 and round(res["scaled"][1], 3) == 0.046 and res["scaled"][2] == 0
    assert round(res["none"][0], 2) == 0.69 and round(res["none"][1], 2) == 0.77 and round(res["none"][2], 2) == 0.42
    assert round(res["width"][0], 2) == 5.54 and round(math.log(256), 2) == 5.55
    # seed 0 is one draw: the spread over ten seeds
    ent, top, hard, ent8 = [], [], [], []
    for seed in range(10):
        q, k = random_qk(64, 256, seed)
        p, p8 = torch.softmax(q @ k.T, -1), torch.softmax(q @ k.T / 8, -1)
        ent.append(entropy(p).mean().item())
        top.append(p.max(-1).values.mean().item())
        hard.append((p.max(-1).values > 0.9).double().mean().item())
        ent8.append(entropy(p8).mean().item())
    assert round(np.mean(ent), 2) == 0.73 and [round(min(ent), 2), round(max(ent), 2)] == [0.69, 0.80]
    assert round(np.mean(top), 2) == 0.76 and [round(min(top), 2), round(max(top), 2)] == [0.73, 0.78]
    assert round(np.mean(hard), 2) == 0.38 and [round(min(hard), 2), round(max(hard), 2)] == [0.29, 0.43]
    assert [round(min(ent8), 2), round(max(ent8), 2)] == [5.03, 5.07]


def test_q17():
    t, d, r = 8192, 128, 128
    assert round(4 * t * t * d / 1e10, 1) == 3.4 and round(4 * t * d * r / 1e8, 1) == 5.4 and t // r == 64
    g = torch.Generator().manual_seed(0)
    phq, phk = torch.rand(50, 8, generator=g, dtype=D64), torch.rand(50, 8, generator=g, dtype=D64)
    v = torch.randn(50, 4, generator=g, dtype=D64)
    assert torch.allclose((phq @ phk.T) @ v, phq @ (phk.T @ v))


def test_q18():
    assert 50 * 400 == 20_000 and round(2 * 50 * 400 * 512 / 1e7, 1) == 2.0
    kv = 2 * 2 * 400 * 512**2
    assert round(kv / (2 * 2 * 50 * 400 * 512)) == 10
    assert round(kv / 1e8, 1) == 4.2 and round(kv / (2 * 50 * 400 * 512)) == 20 and 2 * 400 * 512 * 2 == 819_200


def test_q19():
    per_layer = 8 * 12 * 2048**2 * 2
    assert round(per_layer / 1e6) == 805 and round(12 * per_layer / 1e9, 1) == 9.7
    assert round(12 * 8 * 12 * 8192**2 * 2 / 1e9) == 155 and round(2 * 8 * 12 * 2048 * 4 / 1e6, 1) == 1.6


def test_q20():
    p, n = 0.1, 100
    assert round(math.sqrt(p / (1 - p) / n), 3) == 0.033 and round(math.sqrt(p / (1 - p)), 2) == 0.33
    g = torch.Generator().manual_seed(0)
    keep = (torch.rand(200_000, n, generator=g, dtype=D64) > p) / (1 - p)
    sums = (keep / n).sum(1)
    assert abs(sums.mean().item() - 1) < 1e-3 and round(sums.std().item(), 4) == 0.0333


def test_q21():
    def sig(x):
        return 1 / (1 + math.exp(-x))

    assert [f"{sig(x) * (1 - sig(x)):.2g}" for x in (0, math.log(99), 11.3)] == ["0.25", "0.0099", "1.2e-05"]
    q, k = random_qk(64, 256)
    norms = {}
    for s in (8.0, 1.0):
        p = torch.softmax(q @ k.T / s, -1)
        jac = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)
        norms[s] = (torch.linalg.matrix_norm(jac, 2), p.max(-1).values.median().item())
    assert round(norms[8.0][0].median().item(), 3) == 0.038 and (norms[8.0][0] < 0.01).sum() == 0
    assert round(norms[1.0][0].median().item(), 2) == 0.21 and round((norms[1.0][0] < 0.01).double().mean().item(), 2) == 0.14
    assert round(norms[8.0][1], 2) == 0.04 and round(1 / 256, 4) == 0.0039
    med, low, med8 = [], [], []
    for seed in range(10):
        q, k = random_qk(64, 256, seed)
        for s, out in ((1.0, med), (8.0, med8)):
            p = torch.softmax(q @ k.T / s, -1)
            n = torch.linalg.matrix_norm(torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2), 2)
            out.append(n.median().item())
            if s == 1.0:
                low.append((n < 0.01).double().mean().item())
    assert [round(min(med), 2), round(max(med), 2)] == [0.19, 0.27] and [round(min(low), 2), round(max(low), 2)] == [0.09, 0.14]
    assert [round(min(med8), 3), round(max(med8), 3)] == [0.036, 0.039]
    u = torch.full((2,), 0.5, dtype=D64)
    assert math.isclose(torch.linalg.matrix_norm(torch.diag(u) - torch.outer(u, u), 2).item(), 0.5)


def test_q22():
    assert round(math.exp(-5), 4) == 0.0067 and round(math.exp(-10 / 256), 3) == 0.962
    assert round(math.log(100) * 2, 1) == 9.2 and round(math.log(100) * 256) == 1179
    assert f"{math.log(100) / 1e5:.1e}" == "4.6e-05"


def test_q23():
    t = 4
    reads = {}
    for k in (0, 1, 2):
        hidden = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=k)
        allowed = ~hidden
        reads[k] = (torch.nonzero(allowed[0]).flatten().tolist(), torch.nonzero(allowed[-1]).flatten().tolist(),
                    int(allowed.sum()))
        scores = torch.zeros(t, t, dtype=D64).masked_fill(hidden, -math.inf)
        first_row = torch.softmax(scores, -1)[0]
        assert torch.isnan(first_row).all() == (k == 0)
    assert reads[1] == ([0], [0, 1, 2, 3], 10) and reads[0] == ([], [0, 1, 2], 6) and reads[2] == ([0, 1], [0, 1, 2, 3], 13)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(t, 8, generator=g, dtype=D64)

    def layer(inp, k):
        hidden = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=k)
        return torch.softmax((inp @ inp.T).masked_fill(hidden, -math.inf), -1) @ inp

    x2 = x.clone()
    x2[1] += 1.0
    assert not torch.allclose(layer(x, 2)[0], layer(x2, 2)[0]) and torch.allclose(layer(x, 1)[0], layer(x2, 1)[0])
    assert 10 == t * (t + 1) // 2


def chain_sum(dtype, term, n):
    s, w = torch.tensor(0.0, dtype=dtype), torch.tensor(term, dtype=dtype)
    for _ in range(n):
        s = s + w
    return s.item()


def test_q24():
    assert torch.finfo(torch.bfloat16).eps == 2**-7 and torch.finfo(torch.float16).eps == 2**-10
    assert chain_sum(torch.bfloat16, 2**-15, 32_768) == 2**-7 == chain_sum(torch.bfloat16, 2**-15, 256)
    assert chain_sum(torch.float16, 2**-15, 32_768) == 2**-4 == chain_sum(torch.float16, 2**-15, 2048)
    assert torch.full((32_768,), 2**-15, dtype=torch.bfloat16).float().sum().item() == 1.0
    assert chain_sum(torch.bfloat16, 2**-10, 4096) == 0.25


def test_q25():
    n, layers, d = 7e9, 32, 4096
    att = 2 * layers * 131_072 * d
    assert round(att / 1e10, 1) == 3.4 and round(att / (2 * n), 1) == 2.5 and round(n / (layers * d), -2) == 53_400
    short = 2 * layers * 4096 * d
    assert round(100 * short / (2 * n + short)) == 7 and att / (2 * n + att) > 2 / 3 and round((2 * n + att) / (2 * n), 2) == 3.45


def test_q26():
    gaps = [math.log(0.99 * (n - 1) / 0.01) for n in (2, 1000, 10**6)]
    assert [round(x, 1) for x in gaps] == [4.6, 11.5, 18.4]
    assert round(math.exp(gaps[1]) / (math.exp(gaps[1]) + 10**6 - 1), 2) == 0.09
    assert round(99 / (99 + 999), 2) == 0.09


def test_q27():
    w, t = 4096, 32_768
    full = sum(range(1, t + 1))
    win = sum(min(i, w) for i in range(1, t + 1))
    assert 32 * (w - 1) == 131_040 and (full, win) == (536_887_296, 125_831_168) and round(full / win, 2) == 4.27
    assert t // w == 8 and round(131_040 / 1023, 1) == 128.1


def rope(x, pos):
    d = x.shape[-1]
    ang = pos[:, None] * 10000 ** (-torch.arange(0, d, 2, dtype=D64) / d)[None]
    c, s = torch.cos(ang), torch.sin(ang)
    out = torch.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out


def test_q28():
    g = torch.Generator().manual_seed(1)
    q, k = torch.randn(5, 64, generator=g, dtype=D64), torch.randn(5, 64, generator=g, dtype=D64)
    p0 = torch.arange(5, dtype=D64)
    shift = (rope(q, p0) @ rope(k, p0).T - rope(q, p0 + 4) @ rope(k, p0 + 4).T).abs().max().item()
    assert shift < 1e-13
    mask = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert (mask.cumsum(0) - 1).clamp_min(0)[4:].tolist() == [0, 1, 2, 3, 4]


def test_q29():
    s1, s2, v1, v2 = np.array([1.0, 2]), np.array([3.0, 0]), np.array([1.0, 2]), np.array([3.0, 4])

    def summary(s, v):
        m = s.max()
        e = np.exp(s - m)
        return m, e.sum(), (e * v).sum() / e.sum()

    (m1, l1, o1), (m2, l2, o2) = summary(s1, v1), summary(s2, v2)
    m = max(m1, m2)
    a1, a2 = l1 * math.exp(m1 - m), l2 * math.exp(m2 - m)
    o = (a1 * o1 + a2 * o2) / (a1 + a2)
    exact = softmax(np.r_[s1, s2]) @ np.r_[v1, v2]
    assert math.isclose(o, exact) and round(exact, 4) == 2.6209
    assert (round(l1, 3), round(o1, 3), round(l2, 3), round(o2, 3)) == (1.368, 1.731, 1.050, 3.047)
    assert round(a1, 3) == 0.503 and round(a1 + a2, 3) == 1.553 and round(o, 3) == 2.621


def test_q30():
    theta = 10000 ** (-np.arange(0, 128, 2) / 128)

    def score(dist):
        return np.cos(dist * theta).sum() / 64

    assert [round(score(x), 3) for x in (1, 10, 100, 1000, 10_000)] == [0.970, 0.669, 0.477, 0.159, -0.028]
    curve = np.array([score(x) for x in range(20_001)])
    assert (np.diff(curve[:2000]) > 0).sum() > 100 and round(curve.min(), 2) == -0.28 and abs(curve.argmin() - 17_000) < 500
    q, k = torch.ones(1, 128, dtype=D64), torch.ones(1, 128, dtype=D64)
    for dist in (0, 10, 1000):
        s = (rope(q, torch.tensor([float(dist)], dtype=D64)) @ rope(k, torch.zeros(1, dtype=D64)).T).item() / 128
        assert math.isclose(s, score(dist), abs_tol=1e-12)
    assert round(2 * math.pi * 500_000 ** (126 / 128) / 1e6, 1) == 2.6

