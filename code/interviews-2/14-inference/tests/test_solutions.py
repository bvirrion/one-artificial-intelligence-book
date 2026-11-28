"""Every number printed in the answers to Book 21, chapter 14 (Inference): the roofline decode step, KV memory and
paging, prefill and prefix caching, batching against latency and cost, quantisation on the roofline and in a seeded
head, paired sample sizes, speculative decoding (expected tokens, speed-up, batch crossover, lab.speculative.verify),
lab.servesim simulations of batching, chunking and load, admission, long-context cost, LRU prefix caching and tensor
parallel serving."""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_infer as inf  # noqa: E402

NONNUMERIC = {}
KV = inf.KV_PER_TOKEN
POOL = 60e9


def step(b):
    return 8e-3 + 1e-4 * b


def test_q1():
    assert inf.decode_step(1) == 0.008 and 1 / inf.decode_step(1) == 125 and 64 / inf.decode_step(64) == 8000
    assert 2 * 8e9 * 125 == 2e12


def test_q2():
    a = 1000 / 25_000 + 500 * 16e9 / 4e12 / 64
    b = 1000 / 50_000 + 500 * 16e9 / 2e12 / 64
    assert round(a, 3) == 0.071 and round(b, 3) == 0.083 and round(100 * (1 - a / b)) == 14
    a2 = 20_000 / 25_000 + 200 * 16e9 / 4e12 / 64
    b2 = 20_000 / 50_000 + 200 * 16e9 / 2e12 / 64
    assert round(a2, 2) == 0.81 and round(b2, 2) == 0.43 and round(b2 / a2, 1) == 0.5
    assert round(400e12 / (2 * 8e9)) == 25_000 and 500 * 0.004 / 64 == 0.03125


def test_q3():
    assert round(2 * 8e9 * 4000 / 400e12, 2) == 0.16 and 4000 * 0.008 == 32 and round(32 / 0.16) == 200


def test_q4():
    assert KV == 131_072 and 80 - 16 - 4 == 60 and round(POOL / KV) == 457_764 and int(POOL / KV / 3000) == 152
    assert int(POOL / (4 * KV) / 3000) == 38
    assert 2 * 8e9 * 400 / 800e12 == 0.008


def test_q5():
    assert int(POOL / (8192 * KV)) == 55 and round(100 * 8 / 3000, 2) == 0.27 and round(100 * (1 - 3000 / 8192)) == 63


def test_q6():
    assert 150 * 2000 == 300_000 and round(298_000 * KV / 1e9) == 39 and round(2000 * 2 * 8e9 / 400e12, 2) == 0.08


def test_q7():
    assert [inf.decode_step(1, weight_bytes=b) for b in (16e9, 8e9)] == [0.008, 0.004]
    assert round(inf.decode_step(1, weight_bytes=8e9 * (4 + 16 / 32) / 8) * 1e3, 2) == 2.25


def test_q8():
    assert round(inf.expected_tokens(0.8, 4), 2) == 3.36


def test_q9():
    ends = [0.16 * (i + 1) for i in range(10)]
    assert round(sum(ends) / 10, 2) == 0.88 and round(ends[-1], 2) == 1.6


def test_q10():
    assert math.ceil(4000 / 512) == 8 and round(8 * 0.040, 2) == 0.32 and round(0.16 + 0.02, 2) == 0.18


def test_q11():
    assert [round(step(b) * 1e3, 1) for b in (1, 64, 256)] == [8.1, 14.4, 33.6]
    assert [round(b / step(b)) for b in (1, 64, 256)] == [123, 4444, 7619]
    assert round((25e-3 - 8e-3) / 1e-4) == 170 and round(170 / step(170)) == 6800 and round(1 / 1e-4) == 10_000


def test_q12():
    assert round(3000 * 2 * 8e9 / 400e12, 2) == 0.12 and round(3000 * KV / 1e6) == 393
    assert round(3000 * KV / 25e9 * 1e3) == 16 and round(2 * 3000 * KV / 25e9 * 1e3) == 31


def test_q13():
    assert round(6000 * 40e-6, 2) == 0.24 and round(1800 * 40e-6, 3) == 0.072


def test_q14():
    b = 512
    bf16 = inf.decode_step(b)
    w4 = inf.decode_step(b, weight_bytes=4e9)
    w8a8 = inf.decode_step(b, weight_bytes=8e9, flops=1600e12)
    assert [round(x * 1e3, 2) for x in (bf16, w4, w8a8)] == [10.24, 10.24, 5.12] and round(2 * 8e9 * 512 / 1e12, 1) == 8.2
    assert [inf.decode_step(1, weight_bytes=w) * 1e3 for w in (4e9, 8e9, 16e9)] == [2, 4, 8]
    assert 4.5 / 8 * 8e9 / 2e12 == 2.25e-3  # 4-bit with group scales


def test_q15():
    assert round(inf.mcnemar_n(0.04, 0.01)) == 3136 and round(inf.unpaired_n(0.7, 0.01)) == 32_928
    assert round(2 * inf.unpaired_n(0.7, 0.01)) == 65_856 and round(2 * inf.unpaired_n(0.7, 0.01) / 3136) == 21


def test_q16():
    s = [round(inf.speedup(0.8, k, 0.1), 2) for k in range(1, 9)]
    assert s == [1.64, 2.03, 2.27, 2.40, 2.46, 2.47, 2.45, 2.40] and s.index(max(s)) + 1 == 6


def test_q17():
    assert round(inf.tv_acceptance([0.5, 0.3, 0.15, 0.05], [0.4, 0.4, 0.1, 0.1]), 2) == 0.85


def test_q18():
    kv = 12 * 32_768 * KV
    assert round(kv / 1e9, 1) == 51.5 and round(inf.decode_step(12, 1, 32_768) * 1e3, 1) == 33.8
    assert round(12 / inf.decode_step(12, 1, 32_768)) == 355 and 12 / 0.008 == 1500


def test_q19():
    per_m = [2.5 / (b / step(b) * 3600 * 0.6) * 1e6 for b in (170, 420)]
    assert [round(x, 2) for x in per_m] == [0.17, 0.14] and round(420 / step(420)) == 8400
    assert int(POOL / KV / 1000) == 457 and round(100 * (1 - per_m[1] / per_m[0])) == 19


def test_q20():
    rate = 400e12 / (2 * 8e9)
    assert rate == 25_000 and 20 * 4000 / rate == 3.2 and 20 * 400 * 0.025 == 200
    assert round(200 * 4200 * KV / 1e9) == 110 and math.ceil(200 * 4200 * KV / POOL) == 2
    assert round(4000 * KV / 1e6) == 524 and round(20 * 4000 * KV / 1e9) == 10


def test_q21():
    assert round(POOL / (KV / 2) / 1e3) == 916 and int(POOL / (KV / 2) / 3000) == 305
    assert round(12 * 32_768 * KV / 2 / 1e9, 1) == 25.8 and round(inf.decode_step(12, 1, 32_768, kv_bytes=KV / 2) * 1e3, 1) == 20.9


def test_q22():
    miss = math.comb(7, 2) / math.comb(8, 2)
    assert miss == 0.75 and [round(100 * (1 - miss**n)) for n in (1, 8)] == [25, 90] and 1 - miss**64 > 1 - 1e-7


def test_q23():
    assert 8 * 3500 == 28_000 and 3000 + 8 * 500 == 7000 and 3000 / 16 == 187.5


def test_q24():
    s, c = inf.serve(4, scheduler="static"), inf.serve(4)
    assert round(s["tokens_per_s"]) == 1159 and round(c["tokens_per_s"]) == 1204
    assert round(s["ttft"][50], 1) == 5.4 and round(c["ttft"][50], 3) == 0.075
    assert round(s["ttft"][99], 1) == 9.9 and round(c["ttft"][99], 2) == 0.20
    assert round(100 * s["met"], 1) == 0.8 and c["met"] == 1.0
    assert round(s["itl"][99] * 1e3) == 17 and round(c["itl"][99] * 1e3) == 84


def test_q25():
    out = {ch: inf.serve(5, chunk=ch) for ch in (None, 256, 512, 2048)}
    t = {ch: (round(r["ttft"][50], 3), round(r["ttft"][99], 2)) for ch, r in out.items()}
    g = {ch: (round(r["itl"][50] * 1e3), round(r["itl"][99] * 1e3)) for ch, r in out.items()}
    assert t == {None: (0.079, 1.10), 256: (0.222, 1.51), 512: (0.118, 0.78), 2048: (0.084, 0.71)}
    assert g == {None: (15, 90), 256: (23, 30), 512: (15, 41), 2048: (14, 95)}
    assert round(100 * out[256]["met"]) == 96 and round(100 * out[512]["met"], 1) == 99.4


def test_q26():
    r = {b: inf.spec_at_batch(b) for b in (1, 64, 128, 256, 512)}
    assert [round(r[b][1]) for b in (1, 64, 128, 256, 512)] == [336, 336, 227, 122, 63]
    assert round(r[1][0]) == 125 and round(r[512][0]) == 98 and round(inf.decode_step(256, 5) * 1e3, 1) == 25.6
    t = inf.expected_tokens(0.8, 4) / 125 - 2e-3
    assert round(t * 1e3, 1) == 24.9 and round(t * 800e12 / (2 * 8e9 * 5)) == 249


def test_q27():
    out, right = inf.greedy_flips()
    assert round(100 * right) == 86
    r = {k: (round(100 * e, 1), round(100 * f, 1), round(100 * w, 1)) for k, (e, f, w) in out.items()}
    assert r["int8 channel"][:2] == (1.9, 1.7) and r["int8 tensor"][:2] == (20.7, 5.7)
    assert r["int4 group 32"][:2] == (13.1, 3.9) and (round(r["int4 channel"][0]), round(100 * out["int4 channel"][1])) == (32, 11)
    assert r["int4 tensor"][0] == 97.5 and round(r["int4 tensor"][1]) == 92
    assert max(v[2] for k, v in r.items() if k != "int4 tensor") == 0.2


def test_q28():
    acc, dist = inf.verify_check([0.5, 0.3, 0.15, 0.05], [0.4, 0.4, 0.1, 0.1])
    assert round(acc, 3) == 0.851 and [round(x, 3) for x in dist] == [0.502, 0.299, 0.149, 0.050]
    assert round(math.sqrt(0.85 * 0.15 / 20_000), 4) == 0.0025
    p, q = np.array([0.5, 0.3, 0.15, 0.05]), np.array([0.4, 0.4, 0.1, 0.1])
    wrong = np.minimum(p, q) + 0.15 * p
    assert [round(x, 3) for x in wrong[:2]] == [0.475, 0.345]


def test_q29():
    met = {(r, c): inf.serve(r, chunk=c)["met"] for r in (4.5, 5, 5.5) for c in (None, 512)}
    assert met[(4.5, None)] == met[(4.5, 512)] == 1.0
    assert [round(100 * met[k], 1) for k in ((5, None), (5, 512), (5.5, None), (5.5, 512))] == [98.6, 99.4, 82.7, 84.3]
    good = [round(inf.serve(r)["goodput"], 2) for r in (6, 8, 10)]
    assert good == [3.65, 0.52, 0.37] and round(inf.serve(8)["tokens_per_s"], -2) == 1900


def test_q30():
    a, b = int(POOL / KV / 5000), int(POOL / KV / 3150)
    assert (a, b) == (91, 145) and [round(x / step(x)) for x in (a, b)] == [5322, 6444]
    assert round(100 * (6444 / 5322 - 1)) == 21 and round(POOL / KV) == 457_764


def test_q31():
    lin, att = 2 * 8e9 * 1e5, 2 * 32 * 1e10 * 4096
    assert lin == 1.6e15 and round(att / 1e15, 1) == 2.6 and round((lin + att) / 400e12, 1) == 10.6
    assert round(4 * 1e5 * KV / 1e9) == 52 and round(inf.decode_step(4, 1, 1e5) * 1e3) == 34
    assert round(1000 * inf.decode_step(4, 1, 1e5)) == 34
    short = 2 * 8e9 + 2 * 32 * 2000 * 4096
    assert round((lin + att) / 1e5 / short, 1) == 2.6 and int(POOL / KV / 3000) == 152


def test_q32():
    r = {c: inf.lru_hits(c) for c in (10, 50, 200)}
    assert [round(100 * r[c][0]) for c in (10, 50, 200)] == [30, 57, 78]
    assert [round(100 * r[c][1]) for c in (10, 50, 200)] == [48, 69, 84]


def test_q33():
    ar = 10e-6 + 64 * 4096 * 2 / 100e9
    tp = 8e9 / 2e12 + 64 * ar
    assert round(ar * 1e6) == 15 and round(64 * ar * 1e3, 1) == 1.0 and round(tp * 1e3, 1) == 5.0
    assert round(0.008 / tp, 1) == 1.6 and round(64 / tp / 2, -1) == 6430 and round(100 * (1 - 64 / tp / 2 / 8000)) == 20
    assert round(64 * ar / tp, 1) == 0.2 and 80 - 8 - 4 == 68


def test_q34():
    assert 200 * 800 == 160_000 and 160_000 / 25_000 == 6.4 and math.ceil(6.4 * 1.3) == 9
    assert round((40e-3 - 8e-3) / 1e-4) == 320 and round(step(256) * 1e3, 1) == 33.6
    assert round(POOL / KV / 2150) == 213 and round(POOL / (KV / 2) / 2150) == 426
    tps = 256 / step(256)
    assert round(tps) == 7619 and round(60_000 / tps, 1) == 7.9 and math.ceil(60_000 / tps * 1.3) == 11
    assert round(200 * 300 * step(256)) == 2016 and 20 * 2.5 == 50 and 60_000 * 3600 == 216e6
    assert round(50 / 216, 2) == 0.23 and round(2 * 50 / 216, 2) == 0.46
    kv8 = KV / 2
    def step8(b):
        return 8e-3 + 1e-4 * b + b * 2150 * kv8 / 2e12
    big = max(b for b in range(1, 400) if step8(b) <= 0.040)
    assert big == 187 and round(step8(big) * 1e3, 1) == 39.9 and round(2150 * kv8 / 2e12 * 1e3, 2) == 0.07
    tps8 = big / step8(big)
    assert round(tps8, -1) == 4690 and round(60_000 / tps8, 1) == 12.8 and math.ceil(60_000 / tps8 * 1.3) == 17
    assert (9 + 17) * 2.5 == 65 and round(65 / 216, 2) == 0.30 and round(2 * 65 / 216, 2) == 0.60
    assert round(200 * 300 * step8(big)) == 2392


def test_q35():
    assert round(100 * (1 - 0.60 / 0.75)) == 20
