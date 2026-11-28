"""Every number printed in the answers to Book 21, chapter 3 (Modern Architectures): cache and parameter arithmetic,
seeded routers, a fixed-size state against softmax attention on associative recall, and decay in bfloat16."""

import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_arch as ar  # noqa: E402

NONNUMERIC = {}


def test_q1():
    out = {}
    for kv in (32, 8, 1):
        per = ar.kv_bytes(32, kv, 128)
        out[kv] = (per, per * 8192, int(40e9 // (per * 8192)))
    assert out[32] == (524_288, 4_294_967_296, 9) and out[8][2] == 37 and out[1][2] == 298
    assert round(out[8][1] / 1e9, 2) == 1.07 and round(out[1][1] / 1e6) == 134


def test_q2():
    removed = 2 * 4096 * (4096 - 1024) * 32
    assert removed == 805_306_368 and round(100 * removed / 8.03e9) == 10


def test_q3():
    z = np.array([2.0, 1.0, 0.5, -1.0])
    p = np.exp(z) / np.exp(z).sum()
    assert np.allclose(p.round(3), [0.609, 0.224, 0.136, 0.030])
    assert np.allclose((p[:2] / p[:2].sum()).round(3), [0.731, 0.269])
    assert round(p[0] + p[1], 3) == 0.834


def test_q4():
    per = ar.kv_bytes(32, 8, 128)
    assert per == 131_072 and round(per * 131_072 / 1e9, 1) == 17.2 and round(2 * 8.03e9 / 1e9, 1) == 16.1


def test_q5():
    assert 2 * 2048 * 16 == 65_536 and 2 * 2048 * 8192 == 33_554_432 and 33_554_432 // 65_536 == 512


def test_q6():
    assert math.log2(8192) == 13 and 2 * 13 == 26 and 2 * 8192 == 16_384
    assert 8192 * 13 == 106_496  # the 13-level scan's work


def test_q7():
    t, w = 131_072, 4096
    assert round(100 * (24 * w + 8 * t) / (32 * t), 1) == 27.3
    assert round(17.18 * 0.2734, 2) == 4.70


def test_q8():
    weights = 2 * 8.03e9
    mha = 64 * 4096 * ar.kv_bytes(32, 32, 128)
    gqa = 64 * 4096 * ar.kv_bytes(32, 8, 128)
    assert round(mha / 1e9, 1) == 137.4 and round(gqa / 1e9, 1) == 34.4
    assert round((weights + mha) / 1e9, 1) == 153.5 and round((weights + gqa) / 1e9, 1) == 50.4
    assert round((weights + mha) / (weights + gqa), 2) == 3.04
    one_mha, one_gqa = 4096 * ar.kv_bytes(32, 32, 128), 4096 * ar.kv_bytes(32, 8, 128)
    assert round(one_mha / 1e9, 1) == 2.1 and round(100 * (1 - (weights + one_gqa) / (weights + one_mha))) == 9


def test_q9():
    assert round(2048 / 576, 2) == 3.56 and round(8192 / 576, 1) == 14.2
    assert round(576 * 2 * 32 * 131_072 / 1e9, 2) == 4.83


def test_q10():
    c = ar.count(4096, 32, 32, 8, 32_000, False, experts=8, expert_ff=14_336, dense_layers=0)
    total, active = ar.totals(c, 4096, k=2)
    assert total == 46_702_792_704 and active == 12_879_925_248
    assert round(total / active, 1) == 3.6 and round(2 * total / 1e9, 1) == 93.4 and round(2 * active / 1e9, 1) == 25.8
    assert c["expert"] == 176_160_768 and c["router"] == 32_768
    assert round(6 * active / 1e10, 1) == 7.7 and round(6 * total / 1e11, 1) == 2.8
    assert c["moe_block"] == 1_451_270_144 and c["attn"] + 2 * c["expert"] + c["router"] + 8192 == 394_305_536


def test_q11():
    ch = ar.route(8192, 8, 2, 1.0)
    assert ar.loads(ch, 8).tolist() == [3450, 3000, 2564, 2128, 1769, 1428, 1185, 860]
    assert [round(ar.dropped_share(ch, 8, f), 3) for f in (1.0, 1.25, 2.0)] == [0.180, 0.081, 0.0]
    flat = ar.route(8192, 8, 2, 0.0)
    assert round(ar.dropped_share(flat, 8, 1.0), 4) == 0.0071 and ar.dropped_share(flat, 8, 1.25) == 0.0
    assert math.floor(1.25 * 8192 * 2 / 8) == 2560 and 8192 * 2 // 8 == 2048


def test_q12():
    assert math.comb(64, 8) == 4_426_165_368
    assert 8 * 3 * 4096 * (14_336 // 8) == 3 * 4096 * 14_336
    assert 4096 * 64 == 262_144 and 4096 * 8 == 32_768


def test_q13():
    dh = 128
    assert dh * dh == 16_384 and 2 * 64 * dh == 16_384
    assert 4 * dh * dh == 4 * 128 * dh  # per-step FLOPs equal at a context of d_h tokens


def test_q14():
    assert round(17.18 / 8, 2) == 2.15


def test_q15():
    c = ar.count(2048, 24, 16, 16, 151_936, True, dense_ff=11_008)
    total, _ = ar.totals(c, 2048)
    assert total == 2_337_114_112 and c["tables"] == 311_164_928 and round(100 * c["tables"] / total, 1) == 13.3
    per = ar.kv_bytes(24, 16, 128)
    assert per == 196_608 and round(per * 32_768 / 1e9, 2) == 6.44
    assert round(11_008 / 2048, 3) == 5.375 and round(8 / 3, 3) == 2.667


def test_q16():
    docs, toks = ar.lognormal_shares(1000, 1.5, 32_768)
    assert round(100 * docs, 1) == 1.0 and round(100 * toks, 1) == 20.4
    assert round(math.exp(math.log(1000) + 1.5**2 / 2)) == 3080


def test_q17():
    assert round(ar.straggler(ar.route(8192, 8, 2, 1.0), 8), 3) == 1.685
    assert round(ar.straggler(ar.route(8192, 8, 2, 0.5), 8), 3) == 1.331
    assert round(ar.straggler(ar.route(8192, 8, 2, 0.0), 8), 3) == 1.019


def test_q18():
    layer = 8192 * 2 * 4096 * 2
    assert round(layer / 1e6) == 134 and round(2 * layer * 32 / 1e9, 2) == 8.59
    step = 4 * layer * 32
    assert round(step / 1e9, 1) == 17.2 and round(1000 * step / 400e9) == 43 and round(1000 * step / 50e9) == 344
    flops = 6 * 12_879_925_248 * 8192
    assert round(flops / 1e14, 2) == 6.33 and round(flops / 4e14, 2) == 1.58
    assert round(100 * 0.344 / 1.58) == 22 and round(100 * 0.043 / 1.58, 1) == 2.7


def test_q19():
    got = [round(ar.experts_touched(b), 2) for b in (1, 4, 16, 64)]
    assert got == [2.0, 5.47, 7.92, 8.0]
    assert round(ar.experts_touched_sim(4, trials=5000), 2) == 5.48
    assert math.comb(7, 2) / math.comb(8, 2) == 0.75
    assert round(93.4 / 64, 2) == 1.46 and round(25.8 / 64, 2) == 0.40


def test_q20():
    state = {k: ar.recall(k, 64, "state") for k in (8, 16, 64, 256)}
    assert state == {8: 1.0, 16: 1.0, 64: 0.99921875, 256: 0.7541015625}
    assert ar.recall(512, 64, "state", trials=5) == 0.327734375 and ar.recall(1024, 64, "state", trials=5) == 0.0955078125
    assert all(ar.recall(k, 64, "softmax", trials=5) == 1.0 for k in (64, 256, 1024))
    assert round(math.sqrt(63 / 64), 2) == 0.99 and round(math.sqrt(64 / 255), 2) == 0.50
    assert 64 * 64 == 4096
    cold = [ar.recall(k, 64, "softmax", beta=1 / 8, trials=5) for k in (64, 1024)]
    assert round(100 * cold[0]) == 26 and round(100 * cold[1], 2) == 0.25


def test_q21():
    assert torch.tensor(0.999, dtype=torch.bfloat16).item() == 1.0
    assert ar.decayed(0.999, 1000, torch.bfloat16) == 1.0
    assert round(ar.decayed(0.999, 1000, torch.float32), 3) == 0.368 and round(0.999**1000, 3) == 0.368
    assert torch.tensor(0.99, dtype=torch.bfloat16).item() == 0.98828125
    assert round(ar.decayed(0.99, 100, torch.bfloat16), 3) == 0.303 and round(0.99**100, 3) == 0.366
    assert 2**-8 == 0.00390625 and round(1 - 2**-8, 4) == 0.9961
    assert round(100 * ((1 - 0.98828125) / 0.01 - 1)) == 17 and round(100 * (1 - 0.303 / 0.366)) == 17


def test_q22():
    c = ar.count(2048, 28, 16, 16, 102_400, False, dense_ff=10_944, experts=64, expert_ff=1408, shared=2,
                 dense_layers=1)
    total, active = ar.totals(c, 2048, k=6, shared=2)
    assert total == 16_375_728_128 and active == 2_828_650_496
    assert c["expert"] == 8_650_752 and round(100 * active / total, 1) == 17.3
    assert round(100 * 2 * 102_400 * 2048 / active, 1) == 14.8 and round(1 / (2 * 102_400 * 2048 / active)) == 7
    out_table = 102_400 * 2048
    assert round(100 * out_table / (active - out_table), 1) == 8.0  # of the active compute


def test_q23():
    big, sink = ar.sink_weight(np.zeros(1000), None)
    assert big == 0.001 and sink == 0.0
    big, sink = ar.sink_weight(np.zeros(1000), 8.0)
    assert round(sink, 3) == 0.749 and round(big, 5) == 0.00025


def test_q24():
    mha = ar.kv_bytes(32, 32, 128) * 131_072
    gqa = ar.kv_bytes(32, 8, 128) * 131_072
    assert round(mha / 1e9, 1) == 68.7 and round(16 * mha / 1e12, 2) == 1.10 and math.ceil(16 * mha / 80e9) == 14
    assert round(gqa / 1e9, 1) == 17.2 and round(16 * gqa / 1e9) == 275
    mixed = gqa * (24 * 4096 + 8 * 131_072) / (32 * 131_072)
    assert round(mixed / 1e9, 2) == 4.70 and round(mixed / 2 / 1e9, 2) == 2.35 and round(16 * mixed / 2 / 1e9, 1) == 37.6


def test_q25():
    total, active = 46_702_792_704, 12_879_925_248
    assert round(2 * total / 1e9, 1) == 93.4 and round(2 * active / 1e9, 1) == 25.8
    assert round(2 * total / 80e9, 2) == 1.17
    assert round(ar.experts_touched(64), 2) == 8.0
    per_token_64 = 2 * total / 64
    assert round(per_token_64 / 1e9, 2) == 1.46 and round(2 * active / 64 / 1e9, 2) == 0.40
    assert round(total / active, 1) == 3.6
