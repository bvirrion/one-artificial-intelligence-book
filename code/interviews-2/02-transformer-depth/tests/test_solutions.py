"""Every number printed in the answers to Book 21, chapter 2 (The Transformer in Depth): exact counts, models built
on the meta device and the lab's accounting as second routes, autograd's saved tensors counted, and float64 checks of
masks, positions and norms."""

import math
import sys
from pathlib import Path

import numpy as np
import torch
from lab.accounting import parameters
from lab.gpt import GPT, Block, GPTConfig
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_transformer as tf  # noqa: E402

NONNUMERIC = {}
D64 = torch.float64


def test_q1():
    assert 1e9 / 1024 == 976_562.5 and round(100 / 1024, 3) == 0.098
    assert 1025 - 1 == 1024  # windows of 1,025 tokens give 1,024 predictions each


def test_q2():
    lengths = [300, 500, 224]
    total, within = tf.causal_pairs(1024), sum(tf.causal_pairs(n) for n in lengths)
    assert total == 524_800 and within == 195_600 and total - within == 329_200
    assert round(100 * (total - within) / total, 1) == 62.7 and round(100 * within / total, 1) == 37.3


def test_q3():
    assert 8192 * 4096 == 33_554_432 and round(100 * 33_554_432 / 6.74e9, 2) == 0.50
    p = parameters(GPTConfig(100, 4096, 32, 1, 8192))
    assert p["position"] == 8192 * 4096


def test_q4():
    # Decay alone on a gain of 1: (1 - lr * wd) per step.
    assert round((1 - 3e-4 * 0.1) ** 100_000, 3) == 0.050


def test_q5():
    one = torch.tensor(1.0, dtype=torch.bfloat16)
    assert (one + torch.tensor(1e-3, dtype=torch.bfloat16)).item() == 1.0
    assert (one + torch.tensor(4e-3, dtype=torch.bfloat16)).item() == 1.0078125 and 2**-7 == 0.0078125
    assert (torch.tensor(64.0, dtype=torch.bfloat16) + 0.2).item() == 64.0
    assert (torch.tensor(1.0) + 1e-3).item() == np.float32(1.001)


def test_q6():
    d, n, v, c = 768, 12, 50_257, 1024
    assert tf.gpt2_small() == 124_439_808
    assert n * 12 * d * d == 84_934_656 and v * d == 38_597_376 and c * d == 786_432
    assert n * 13 * d + 2 * d == 121_344
    assert n * 12 * d * d + v * d + c * d + n * 13 * d + 2 * d == 124_439_808
    assert round(100 * v * d / 124_439_808) == 31


def test_q7():
    assert round(8 / 6 - 1, 3) == 0.333


def test_q8():
    tps = 4 * 4096 * 8 * 64
    assert tps == 8_388_608 and round(2e12 / tps) == 238_419


def test_q9():
    assert round(8 * 8192 * 256_000 * 4 / 1e9, 1) == 67.1 and round(8 * 8192 * 256_000 * 2 / 1e9, 1) == 33.6
    assert round(8 * 8192 * 256_000 * 4 / 32 / 1e9, 1) == 2.1


def test_q10():
    assert round(1e-4 * 20**2, 2) == 0.04 and round(2 * 1e-4 * 20, 3) == 0.004
    assert round(1e-4 * 50**2, 2) == 0.25


def test_q11():
    p = np.array([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.8, 0.1, 0.1]])
    assert np.allclose(tf.stationary(p), 1 / 3)
    h1, h2 = tf.conditional_entropy(p, 1), tf.conditional_entropy(p, 2)
    assert round(h1, 3) == 0.639 and round(h2, 3) == 0.877 and round(math.log(3), 3) == 1.099
    assert np.allclose(np.linalg.matrix_power(p, 2)[0], [0.17, 0.17, 0.66])
    assert round(100 * (h2 / h1 - 1)) == 37


def test_q12():
    avg = {t: tf.per_position_loss(np.arange(t)).mean() for t in (256, 1024, 4096)}
    assert [round(avg[t], 3) for t in (256, 1024, 4096)] == [2.239, 2.122, 2.062]
    assert round(float(tf.per_position_loss(np.arange(768, 1024)).mean()), 3) == 2.067
    assert round(float(tf.per_position_loss(np.array([1023]))[0]), 4) == 2.0625


def test_q13():
    assert tf.prefix_lm_pairs(300, 700) == 545_350 and tf.causal_pairs(1000) == 500_500
    assert round(100 * (545_350 / 500_500 - 1), 1) == 9.0


def test_q14():
    base, dh = 10_000, 128
    slow = 2 * math.pi * base ** ((dh - 2) / dh)
    assert round(slow) == 54_410 and round(4 * slow) == 217_641
    assert round(4096 * 4 * 1 / 4) == 4096  # interpolated: 16,384 positions span the angles of 4,096
    b2 = base * 4 ** (dh / (dh - 2))
    assert round(b2) == 40_890
    assert math.isclose(2 * math.pi * b2 ** ((dh - 2) / dh), 4 * slow)
    assert b2 ** 0 == 1  # the fastest pair turns 1 radian per token under either base


def test_q15():
    assert round(100 * math.exp(-1024 / 500), 1) == 12.9 and round(100 * math.exp(-2047 / 500), 1) == 1.7


def test_q16():
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(9, 64, generator=g, dtype=D64), torch.randn(9, 64, generator=g, dtype=D64)
    pos = torch.arange(9)
    a = tf.rope(q, pos) @ tf.rope(k, pos).T
    b = tf.rope(q, pos + 4) @ tf.rope(k, pos + 4).T
    assert torch.allclose(a, b, atol=1e-10)
    table = torch.randn(16, 64, generator=g, dtype=D64)
    s0 = (q + table[pos]) @ (k + table[pos]).T
    s4 = (q + table[pos + 4]) @ (k + table[pos + 4]).T
    assert not torch.allclose(s0, s4)


def test_q17():
    assert round(math.sqrt(128), 2) == 11.31 and f"{math.exp(2 * math.sqrt(128)):.1e}" == "6.7e+09"
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1000, 128, generator=g, dtype=D64) * 50, torch.randn(1000, 128, generator=g, dtype=D64)
    s = tf.rms_norm(q, 0) @ tf.rms_norm(k, 0).T / math.sqrt(128)
    assert s.abs().max() <= math.sqrt(128) + 1e-9


def test_q18():
    assert round(math.sqrt(1 + 2 * 32), 2) == 8.06


def test_q19():
    assert 1 + 64 == 65 and 1 + 64 * (1 / 64) == 2
    assert round(0.02 / math.sqrt(64), 4) == 0.0025


def test_q20():
    c = tf.gated_count(4096, 32, 32, 32, 11_008, 32_000)
    assert c["total"] == 6_738_415_616
    assert [round(100 * c[k] / c["total"], 1) for k in ("attention", "mlp", "tables")] == [31.9, 64.2, 3.9]


def test_q21():
    c = tf.gated_count(4096, 32, 32, 8, 14_336, 128_256)
    assert c["total"] == 8_030_261_248
    assert [round(100 * c[k] / c["total"], 1) for k in ("attention", "mlp", "tables")] == [16.7, 70.2, 13.1]
    full = tf.gated_count(4096, 32, 32, 32, 14_336, 128_256)
    assert round((full["attention"] - c["attention"]) / 1e6) == 805


def test_q22():
    total, table, pos = 124_439_808, 50_257 * 768, 1024 * 768
    non = total - table - pos
    assert non == 85_056_000 and round(total / non, 2) == 1.46
    fwd = 2 * non + 2 * table
    assert round(fwd / 1e6, 1) == 247.3 and round(2 * total / 1e6, 1) == 248.9
    untied = 2 * non + 2 * table
    assert round(6 * (total + table) / (3 * untied), 2) == 1.32 and round((total + table) / 1e6, 1) == 163.0
    assert round(2 * non / 1e6, 1) == 170.1 and round(100 * (1 - 2 * non / fwd)) == 31
    assert round(100 * (2 * total / fwd - 1), 1) == 0.6
    scores = 2 * 1024 * 768 * 12
    assert round(scores / 1e6, 1) == 18.9 and round(100 * scores / fwd, 1) == 7.6
    assert round(100 * (1 - 6 * total / (3 * (fwd + scores)))) == 6


def test_q23():
    d = brentq(lambda d: 12 * (d / 128) * d * d + 50_257 * d - 1.3e9, 100, 1e5)
    assert round(d) == 2328 and round(d / 128, 1) == 18.2
    assert 12 * 18 * 2304**2 + 50_257 * 2304 == 1_262_409_984
    assert 12 * 24 * 2048**2 + 50_257 * 2048 == 1_310_885_888
    assert 12 * 19 * 2432**2 + 50_257 * 2432 == 1_470_759_296 and 12 * 16 * 2048**2 + 50_257 * 2048 == 908_232_704
    assert round(100 * (1_470_759_296 / 1.3e9 - 1)) == 13


def test_q24():
    work = 6 * 6.74e9 * 4_194_304
    assert round(work / 1e17, 2) == 1.70
    mfu = work / 12 / (32 * 1e15)
    assert round(100 * mfu, 1) == 44.2 and round(100 * mfu * 8 / 6, 1) == 58.9
    assert round(4_194_304 / 12 / 32) == 10_923


def test_q25():
    assert f"{math.exp(60):.1e}" == "1.1e+26" and round(1 - math.tanh(1) ** 2, 2) == 0.42
    assert round(30 * math.tanh(10 / 30), 2) == 9.65 and round(30 * math.tanh(60 / 30), 2) == 28.92


def test_q26():
    floor = tf.label_smoothing_floor(128_000, 0.1)
    assert round(floor, 2) == 1.50 and round(0.1 * math.log(128_000 / 0.1), 2) == 1.41
    assert round(tf.label_smoothing_floor(32_000, 0.1), 2) == 1.36


def test_q27():
    g = torch.Generator().manual_seed(1)
    q, k = torch.randn(8, 32, generator=g, dtype=D64), torch.randn(8, 32, generator=g, dtype=D64)
    doc = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
    packed = tf.masked_scores(tf.rope(q, torch.arange(8)), tf.rope(k, torch.arange(8)), doc)
    alone = tf.rope(q[3:], torch.arange(5)) @ tf.rope(k[3:], torch.arange(5)).T
    alone = alone.masked_fill(torch.triu(torch.ones(5, 5, dtype=torch.bool), 1), float("-inf"))
    assert torch.allclose(packed[3:, 3:].softmax(-1), alone.softmax(-1), atol=1e-12)


def test_q28():
    bf = [torch.tensor(float(m), dtype=torch.bfloat16).item() for m in (300, 301, 1000, 1001, 100_000)]
    assert bf == [300.0, 300.0, 1000.0, 1000.0, 99_840.0] and 2 ** (16 - 7) == 512
    i = torch.arange(64, dtype=D64)
    th = 10_000 ** (-2 * i / 128)
    ang32 = (torch.tensor(1e6, dtype=torch.float32) * th.float()).double()
    err = (ang32 - 1e6 * th).abs()
    assert round(err.max().item(), 3) == 0.052 and round(err[1].item(), 3) == 0.052 and err[-8:].max().item() < 1e-4
    one = torch.tensor(1e6, dtype=torch.float32)
    assert (torch.nextafter(one, torch.tensor(2e6)) - one).item() == 0.0625


def test_q29():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(5, 16, generator=g, dtype=D64)
    gain, bias = torch.randn(16, generator=g, dtype=D64), torch.randn(16, generator=g, dtype=D64)
    w, c = torch.randn(7, 16, generator=g, dtype=D64), torch.randn(7, generator=g, dtype=D64)
    rms = (tf.rms_norm(x) * gain) @ w.T + c
    assert torch.allclose(rms, tf.rms_norm(x) @ (w * gain).T + c, atol=1e-12)
    ln = (tf.layer_norm(x) * gain + bias) @ w.T + c
    assert torch.allclose(ln, tf.layer_norm(x) @ (w * gain).T + (c + w @ bias), atol=1e-12)


def test_q30():
    x = torch.ones(4096, dtype=torch.float16)
    x[0] = 300
    assert (x * x)[0].item() == float("inf") and tf.rms_norm(x).abs().max().item() == 0.0
    y = tf.rms_norm(x.float())
    assert round(y[0].item(), 2) == 62.59 and round(y[1].item(), 4) == 0.2086
    assert round(math.sqrt((300**2 + 4095) / 4096), 2) == 4.79
    assert torch.finfo(torch.float16).max == 65_504 and 256**2 > 65_504
    assert tf.rms_norm(x.to(torch.bfloat16)).float()[1].item() == 0.208984375


def test_q31():
    deep, wide = 12 * 48 * 1536**2, 12 * 12 * 3072**2
    assert deep == wide == 1_358_954_496
    assert 48 * 1536 == 73_728 and 12 * 3072 == 36_864


def test_q32():
    for d, h, t in ((256, 4, 128), (512, 4, 128), (256, 8, 128), (256, 4, 256)):
        block = Block(GPTConfig(64, d, h, 1, t))
        x = torch.randn(2, t, d, requires_grad=True)
        assert tf.saved_elements(block, x) / (2 * t) == 16 * d + h * t + 4
    d, h, t = 4096, 32, 4096
    with_probs, flash = 2 * (16 * d + h * t), 2 * 16 * d + 4 * h
    assert with_probs == 393_216 and round(2 * h * t / with_probs, 3) == 0.667
    assert flash == 131_200
    assert round(with_probs * t * 32 / 1e9, 1) == 51.5 and round(flash * t * 32 / 1e9, 1) == 17.2


def test_q33():
    d, n = 4096, 32
    full, every = n * 32 * d, n * 2 * d + 32 * d
    assert full == 1024 * d and every == 96 * d and round(full / every, 1) == 10.7
    k = {kk: n / kk * 2 + kk * 32 for kk in (1, 2, 4, 8)}
    assert min(k, key=k.get) == 1 and k[2] == 96 and k[4] == 144
    assert round(math.sqrt(n * 2 / 32), 2) == 1.41


def test_q34():
    kl = {c: tf.bf16_logit_kl(c, 3.0) for c in (0.0, 30.0, 150.0)}
    assert f"{kl[0.0]:.0e}" == "9e-05" and round(kl[30.0], 4) == 0.0029 and round(kl[150.0], 3) == 0.039
    assert torch.tensor(150.3, dtype=torch.bfloat16).item() == 150.0 and math.isclose(math.exp(0.5), 1.6487, rel_tol=1e-4)
    assert round(math.exp(1.0), 1) == 2.7


def test_q35():
    torch.manual_seed(0)
    model = GPT(GPTConfig(50, 32, 4, 2, 16)).double()
    ids = torch.randint(0, 50, (1, 16))
    full = model(ids)[0]
    for t in range(16):
        assert torch.allclose(model(ids[:, : t + 1])[0, -1], full[t], atol=1e-12)


def test_q36():
    d, n, layers = 4096, 12 * 32 * 4096**2, 32
    for t, share in ((4096, 8.3), (16_384, 33.3)):
        attn = 6 * t * d * layers  # training, causal: 3 x (2 T d per block per token)
        assert round(100 * attn / (6 * n), 1) == share
    assert 16 * 4096 == 4 * 16_384 == 65_536 and round(100 * ((1 + 1 / 3) / (1 + 1 / 12) - 1)) == 23
    assert 2 * 32 * 16_384 == 1_048_576 and 2 * 32 * 4096 == 262_144


def test_q37():
    assert round(8 * 4096 / 3, 2) == 10_922.67 and 11_008 == 43 * 256
    assert 3 * 4096 * (11_008 - 10_923) * 32 == 33_423_360 and round(100 * 33_423_360 / 6.74e9, 1) == 0.5
    assert 50_304 == 393 * 128 and (50_304 - 50_257) * 768 == 36_096


def test_q38():
    c = tf.gated_count(4096, 32, 32, 8, 14_336, 128_256)
    assert round(16 * c["total"] / 1e9, 1) == 128.5 and round(2 * c["total"] / 1e9, 1) == 16.1
    for d, h, kv, ff, t in ((256, 8, 2, 688, 64), (512, 8, 2, 688, 64), (256, 8, 2, 1024, 64), (256, 16, 4, 688, 64)):
        block = tf.GatedBlock(d, h, kv, ff)
        x = torch.randn(2, t, d, requires_grad=True)
        assert tf.saved_elements(block, x) / (2 * t) == 10 * d + 4 * ff + h * t + t / 2 + 2
    d, ff, h, t, blocks = 4096, 14_336, 32, 8192, 32
    per = 2 * (10 * d + 4 * ff)
    assert per == 196_608 and 2 * h * t == 524_288
    assert round((per + 2 * h * t) * t * blocks / 1e9) == 189 and round(per * t * blocks / 1e9, 1) == 51.5
    assert round(2 * d * t * blocks / 1e9, 2) == 2.15 and round(per * t / 1e9, 2) == 1.61
    assert round(t * 128_256 * 4 / 1e9, 1) == 4.2
    assert round(16 * c["total"] / 8 / 1e9, 1) == 16.1 and round(2.15 + 1.61, 1) == 3.8


def test_q39():
    c = tf.gated_count(2048, 20, 16, 4, 5632, 64_000, tied=True)
    assert c["total"] == 1_032_931_328 and 5632 == 22 * 256 and 64_000 == 500 * 128
    assert round(8 * 2048 / 3, 1) == 5461.3
    kv = 2 * 20 * 4 * 128 * 2
    assert kv == 40_960 and round(kv * 8192 / 1e6) == 336 and round(4 * kv * 8192 / 1e9, 2) == 1.34
    body = c["total"] - c["tables"] - 2048
    assert round((2 * body + 2 * 64_000 * 2048) / 1e9, 2) == 2.07
    assert round(c["tables"] / c["total"] * 100, 1) == 12.7
    scores = 2 * 8192 * 2048 * 20
    assert round(scores / 1e9, 2) == 0.67 and round((2 * body + 2 * 64_000 * 2048 + scores) / 1e9, 2) == 2.74
    assert round(2 * 64_000 * 2048 / (2 * body + 2 * 64_000 * 2048), 3) == 0.127


def test_q40():
    g = torch.Generator().manual_seed(3)
    q, k = torch.randn(6, 64, generator=g, dtype=D64), torch.randn(6, 64, generator=g, dtype=D64)
    pos = torch.arange(6)
    trained = tf.rope(q, pos, pairing="interleaved") @ tf.rope(k, pos, pairing="interleaved").T
    wrong = tf.rope(q, pos, pairing="half") @ tf.rope(k, pos, pairing="half").T
    assert not torch.allclose(trained, wrong) and torch.allclose(trained[0, 0], wrong[0, 0])
    perm = tf.interleaved_to_half(64)
    fixed = tf.rope(q[:, perm], pos, pairing="half") @ tf.rope(k[:, perm], pos, pairing="half").T
    assert torch.allclose(trained, fixed, atol=1e-12)
