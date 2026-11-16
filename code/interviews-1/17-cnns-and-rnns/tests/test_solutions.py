"""Every number printed in the answers to Book 20, chapter 17 (Convolutional and Recurrent Networks): shapes and counts
checked against torch layers, exact sums, and a seeded RNN gradient measurement."""

import math

import numpy as np
import torch
from scipy import stats

NONNUMERIC = {}


def out_len(n, k, p=0, s=1, d=1):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def test_q1():
    x = torch.zeros(1, 1, 32)
    for kw, want in [({}, 30), ({"padding": 1}, 32), ({"padding": 1, "stride": 2}, 16), ({"padding": 2, "dilation": 2}, 32)]:
        assert torch.nn.Conv1d(1, 1, 3, **kw)(x).shape[-1] == want
    assert out_len(31, 3, 1, 2) == 16 and out_len(32, 5, 2) == 32


def test_q2():
    full = torch.nn.Conv2d(256, 256, 3, bias=False).weight.numel()
    dw = torch.nn.Conv2d(256, 256, 3, groups=256, bias=False).weight.numel()
    pw = torch.nn.Conv2d(256, 256, 1, bias=False).weight.numel()
    assert (full, dw, pw, dw + pw) == (589_824, 2304, 65_536, 67_840)
    assert round(full / (dw + pw), 1) == 8.7 and round(9 * 32 / 41, 1) == 7.0


def test_q3():
    macs = 56 * 56 * 64 * 64 * 9
    assert macs == 115_605_504 and round(28 * 28 * 64 * 64 * 9 / 1e7, 1) == 2.9


def test_q4():
    r = 1
    for _ in range(3):
        r += 2
    assert r == 7 and 2 * 5 + 1 == 11 and round(1 - 27 / 49, 2) == 0.45


def test_q5():
    lstm = sum(p.numel() for p in torch.nn.LSTM(128, 256).parameters())
    one_bias = 4 * (256 * 384 + 256)
    assert one_bias == 394_240 and lstm == 395_264 == one_bias + 1024
    assert 4 * (512 * 640 + 512) == 1_312_768


def test_q6():
    gru = sum(p.numel() for p in torch.nn.GRU(128, 256).parameters())
    assert 3 * (256 * 384 + 256) == 295_680 and gru == 296_448


def test_q7():
    def field(dils):
        return 1 + 2 * sum(dils)

    assert field([1, 2, 4, 8]) == 31 and field([2**i for i in range(10)]) == 2047 == 2**11 - 1
    assert field([2**i for i in range(10)] * 3) == 6139 and 3 * 8 == 24


def test_q8():
    r, j, fields = 1, 1, []
    for k, s in [(7, 2), (3, 2), (3, 1), (3, 1), (3, 2)]:
        r += (k - 1) * j
        j *= s
        fields.append((r, j))
    assert fields == [(7, 2), (11, 4), (19, 4), (27, 4), (35, 8)]


def test_q9():
    assert round(100 * (1 - (22 / 32) ** 2), 1) == 52.7 and round(100 * (1 - (214 / 224) ** 2), 1) == 8.7


def test_q10():
    sig = [1 / (1 + math.exp(-b)) for b in (0, 1, 3)]
    surv = [f**50 for f in sig]
    assert f"{surv[0]:.1e}" == "8.9e-16" and f"{surv[1]:.1e}" == "1.6e-07" and round(surv[2], 3) == 0.088
    f = 0.5 ** (1 / 50)
    assert round(f, 4) == 0.9862 and round(math.log(f / (1 - f)), 2) == 4.27


def test_q11():
    assert round(1.1**100) == 13_781 and f"{0.9**100:.1e}" == "2.7e-05" and round(1.01**100, 1) == 2.7
    w = torch.diag(torch.tensor([1.1, 0.5], dtype=torch.float64))
    h0 = torch.ones(2, dtype=torch.float64, requires_grad=True)
    h = h0
    for _ in range(100):
        h = w @ h
    h.sum().backward()
    assert math.isclose(h0.grad[0].item(), 1.1**100, rel_tol=1e-12)


def test_q12():
    block = (
        torch.nn.Conv2d(256, 64, 1, bias=False).weight.numel()
        + torch.nn.Conv2d(64, 64, 3, bias=False).weight.numel()
        + torch.nn.Conv2d(64, 256, 1, bias=False).weight.numel()
    )
    assert block == 69_632 and 2 * 9 * 256 * 256 == 1_179_648 and round(1_179_648 / block) == 17
    assert round(block / (9 * 64 * 64), 1) == 1.9


def test_q13():
    u = torch.nn.functional.unfold(torch.zeros(1, 64, 56, 56), 3, padding=1)
    assert tuple(u.shape[1:]) == (576, 3136) and u[0].numel() == 1_806_336
    assert u[0].numel() / (64 * 56 * 56) == 9 and round(u[0].numel() * 4 / 1e6, 1) == 7.2
    assert round(256 * u[0].numel() * 4 / 1e9, 1) == 1.8


def test_q14():
    assert 1 + sum(2**i for i in range(10)) == 1024 and 1 + 2 * sum(2**i for i in range(10)) == 2047
    conv = torch.nn.Conv1d(1, 1, 2, dilation=4, bias=False)
    x = torch.randn(1, 1, 20, requires_grad=True)
    conv(torch.nn.functional.pad(x, (4, 0)))[0, 0, 10].backward()
    assert torch.nonzero(x.grad[0, 0]).flatten().tolist() == [6, 10]


def test_q15():
    a, n = 0.25, 54
    assert round((1 + a) ** n) == 171_057
    paths = stats.binom(n, a / (1 + a))
    assert math.isclose(paths.mean(), 10.8) and round(paths.std(), 1) == 2.9
    assert round(100 * paths.cdf(20), 1) == 99.9
    assert math.isclose(sum(math.comb(n, k) * a**k for k in range(n + 1)), (1 + a) ** n, rel_tol=1e-12)


def test_q16():
    w = torch.ones(1, 1, 3, dtype=torch.float64)
    y = torch.nn.functional.conv_transpose1d(torch.ones(1, 1, 16, dtype=torch.float64), w, stride=2, padding=1)
    assert y.shape[-1] == 31 and set(y[0, 0, 1:-1].tolist()) == {1.0, 2.0}
    y2 = torch.nn.functional.conv_transpose2d(torch.ones(1, 1, 8, 8), torch.ones(1, 1, 3, 3), stride=2, padding=1)
    assert set(y2[0, 0, 1:-1, 1:-1].unique().tolist()) == {1.0, 2.0, 4.0}
    y4 = torch.nn.functional.conv_transpose1d(torch.ones(1, 1, 16), torch.ones(1, 1, 4), stride=2, padding=1)
    assert y4.shape[-1] == 32 and set(y4[0, 0, 1:-1].tolist()) == {2.0}
    k = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64).view(1, 1, 3)
    y5 = torch.nn.functional.conv_transpose1d(torch.ones(1, 1, 16, dtype=torch.float64), k, stride=2, padding=1)
    assert torch.allclose(y5, torch.full_like(y5, 0.5))


def rnn_grad(rho, steps, tanh=True, unit=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = 64
    w = torch.randn(n, n, generator=g, dtype=torch.float64)
    w = w * rho / torch.linalg.eigvals(w).abs().max()
    u = torch.randn(n, n, generator=g, dtype=torch.float64) / n**0.5
    x = torch.randn(steps, n, generator=g, dtype=torch.float64)
    ro = torch.randn(n, generator=g, dtype=torch.float64)
    if unit:
        ro = ro / ro.norm()
    h0 = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    h = h0
    for t in range(steps):
        z = w @ h + u @ x[t]
        h = torch.tanh(z) if tanh else z
    (ro @ h).backward()
    return h0.grad.norm().item()


def test_q17():
    want = {0.9: ("0.014", "2.5e-13", "3.9e-27"), 1.5: ("1.13", "4.5e-04", "2.0e-09"), 3.0: ("275", "1.1e+06", "4.8e+09")}
    for rho, (a, b, c) in want.items():
        g = [rnn_grad(rho, t) for t in (10, 50, 100)]
        assert f"{g[0]:.3g}" == a or f"{g[0]:.2g}" == a
        assert f"{g[1]:.1e}" == b and f"{g[2]:.1e}" == c
    lin = rnn_grad(0.9, 100, tanh=False)
    assert f"{lin:.1e}" == "1.7e-04" and round(lin / 0.9**100) == 6
    # the six is mostly the readout's norm, about 9: a unit readout gives 0.7, other seeds 0.2 to 0.7
    unit = [rnn_grad(0.9, 100, tanh=False, unit=True, seed=s) / 0.9**100 for s in range(3)]
    assert round(unit[0], 1) == 0.7 and all(0.15 < u < 0.75 for u in unit)


def test_q18():
    hw, c = 56 * 56, 256
    act = 2 * hw * c * 4
    dw_macs, dw_bytes = hw * c * 9, act + 9 * c * 4
    full_macs, full_bytes = hw * c * c * 9, act + 9 * c * c * 4
    assert (dw_macs, dw_bytes, full_macs, full_bytes) == (7_225_344, 6_431_744, 1_849_688_064, 8_781_824)
    assert round(dw_macs / dw_bytes, 1) == 1.1 and round(full_macs / full_bytes) == 211
    assert round(dw_bytes / full_bytes, 2) == 0.73 and round(hw * c * 4 / 1e6, 1) == 3.2


def test_q19():
    def seen(left, right, t=20):
        conv = torch.nn.Conv1d(1, 1, 3, dilation=4, bias=False)
        x = torch.randn(1, 1, 40, requires_grad=True)
        conv(torch.nn.functional.pad(x, (left, right)))[0, 0, t].backward()
        return torch.nonzero(x.grad[0, 0]).flatten().tolist()

    assert seen(4, 4) == [16, 20, 24] and seen(8, 0) == [12, 16, 20]


def test_q20():
    for big_l, sd, radius, mass in [(10, 2.58, 5, 0.970), (100, 8.16, 16, 0.957)]:
        w = np.array([1.0])
        for _ in range(big_l):
            w = np.convolve(w, np.ones(3) / 3)
        mid = big_l
        assert round(math.sqrt(2 * big_l / 3), 2) == sd
        cover = [w[mid - r : mid + r + 1].sum() for r in range(big_l + 1)]
        r95 = next(r for r, m in enumerate(cover) if m >= 0.95)
        assert r95 == radius and round(cover[r95], 3) == mass
    assert round(1.96 * math.sqrt(20 / 3), 2) == 5.06 and round(1.96 * math.sqrt(200 / 3), 1) == 16.0
    assert round(16 / 100, 2) == 0.16 and math.isclose(w[0], 3.0**-100, rel_tol=1e-9)
