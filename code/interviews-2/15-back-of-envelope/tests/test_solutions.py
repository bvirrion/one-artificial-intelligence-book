"""Every number printed in the answers to Book 21, chapter 15 (Back-of-the-Envelope Estimates): each estimate and the
exact count behind it, with lab.accounting for parameters, forward FLOPs and training memory, and a seeded Monte Carlo
of a run's cost."""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_estimate as est  # noqa: E402

NONNUMERIC = {}
EFF = est.MFU * est.PEAK
C24 = est.config(2048, 24, 16)


def per_m(tps, util=0.6):
    return est.per_million(tps, util)


def test_q1():
    assert round(12 * 24 * 2048**2 / 1e9, 2) == 1.21 and round(2 * 50_000 * 2048 / 1e9, 1) == 0.2
    assert round(est.rule_params(2048, 24) / 1e9, 1) == 1.4 and round(est.exact_params(C24) / 1e9, 3) == 1.417
    assert round(2048 * 2048 / 1e6, 1) == 4.2 and round(100 * (1 - est.rule_params(2048, 24) / est.exact_params(C24)), 1) == 0.3
    assert round(100 * 2 * 50_000 * 2048 / est.exact_params(C24)) == 14


def test_q2():
    assert 70e9 * 2 / 1e9 == 140 and math.ceil(140 / 80) == 2 and 160 - 140 == 20
    q4 = 70e9 * 4.5 / 8 / 1e9
    assert round(q4) == 39 and round(80 - q4) == 41 and 4 + 16 / 32 == 4.5


def test_q3():
    tps = 1000 * EFF / (6 * 13e9)
    assert round(tps / 1e6, 1) == 5.1 and round(tps * 86_400 / 1e9, -1) == 440
    assert round(260e9 / tps / 3600) == 14 and round(1e12 / tps / 86_400, 1) == 2.3


def test_q4():
    f = est.train_flops(70e9, 1.4e12)
    assert round(f / 1e23, 1) == 5.9 and round(f / EFF / 3600, -3) == 408_000 and round(f / EFF / 3600 * 2, -4) == 820_000
    assert round(0.5 / 0.3, 2) == 1.67


def test_q5():
    assert round(1e9 / 86_400 / 5000, 1) == 2.3


def test_q6():
    assert 16 * 7e9 / 1e9 == 112 and 7e9 * 2 / 1e9 == 14
    lora = 2 * 16 * 4096 * 2 * 32
    assert round(lora / 1e6, 1) == 8.4 and round(lora * 16 / 1e6) == 134 and round(112 / 14.1) == 8
    assert round(7e9 * 4.5 / 8 / 1e9) == 4


def test_q7():
    m = est.train_memory(C24, 8, 2048)
    scores = 2 * 8 * 16 * 2048**2 * 24 * 2
    assert round(m["activations"] / 1e9, 1) == 82.3 and round(scores / 1e9) == 52
    assert round(18 * 2048 * 2 * 8 * 2048 * 24 / 1e9) == 29 and round(8 * 2048 * 50_000 * 2 / 1e9, 1) == 1.6


def test_q8():
    assert 60e9 / 16 / 1e9 == 3.75 and 60e9 / 10 / 1e9 == 6 and 2 + 2 + 4 + 2 == 10


def test_q9():
    t = 6 * 13e9 * 4 * 2**20 / (1024 * EFF)
    assert round(t, 1) == 0.8 and round(0.4 * t / 1.6, 2) == 0.2 and 4 * 2**20 / 1024 == 4096


def test_q10():
    f = est.train_flops(70e9, 15e12)
    assert f == 6.3e24 and round(est.run_seconds(f, 4096) / 86_400) == 45
    assert round(est.run_seconds(f, 4096, 0.3) / 86_400) == 59


def test_q11():
    year = [2 * 70e9 * d * 365 for d in (50e9, 500e9)]
    assert [round(y / 1e24, 1) for y in year] == [2.6, 25.6] and round(100 * year[0] / 6.3e24, -1) == 40
    assert round(year[1] / 6.3e24) == 4


def test_q12():
    assert 15e12 * 4 / 1e12 == 60 and round(4096 * EFF / (6 * 70e9) / 1e6, 1) == 3.9
    assert round(4096 * EFF / (6 * 70e9) * 4 / 1e6) == 16 and 2**16 == 65_536
    assert round(4096 * EFF / (6 * 70e9) * 4 / (4096 / 8) / 1e3) == 30


def test_q13():
    tps, step = est.tokens_per_s_decode(140e9, 4, 64)
    assert round(step * 1e3, 1) == 11.7 and round(tps) == 5486 and round(tps / 4) == 1371 and round(per_m(tps / 4), 2) == 0.68


def test_q14():
    avg = 1e7 * 20 * 400 / 86_400
    assert round(avg, -3) == 926_000 and round(2.5 * avg / 1e6, 1) == 2.3 and round(2.5 * avg / 1371, -1) == 1690


def test_q15():
    f = 2 * 3e8 * 5e11
    assert f == 3e20 and round(f / EFF / 3600) == 208 and round(f / EFF / 3600 * 2, -1) == 420
    assert round(1e9 * 1024 * 2 / 1e12) == 2 and 1e9 * 64 / 1e9 == 64


def test_q16():
    a, sa, r = est.forward_flops_split(est.config(768, 12, 12, block=1024), 1024)
    b, sb, rb = est.forward_flops_split(est.config(768, 12, 12, block=8192), 8192)
    assert round(r / 1e6) == 325 and round(a / 1e6) == 285 and round(100 * (r / a - 1)) == 14
    assert round(rb / 1e6) == 336 and round(b / 1e6) == 554 and round(100 * (1 - rb / b)) == 39
    assert round(100 * sa) == 13 and round(100 * sb) == 55
    assert round(50_000 * 768 / est.exact_params(est.config(768, 12, 12, block=1024)), 2) == 0.24
    tied = r - 2 * 50_000 * 768
    assert round(tied / 1e6) == 248 and round(100 * (1 - tied / a)) == 13


def test_q17():
    long, short = est.train_memory(C24, 1, 32_768)["activations"], est.train_memory(C24, 16, 2048)["activations"]
    s_long, s_short = 2 * 16 * 32_768**2 * 24 * 2, 2 * 16 * 16 * 2048**2 * 24 * 2
    assert round(long / 1e12, 1) == 1.7 and round(short / 1e9) == 165
    assert round(s_long / 1e9) == 1649 and round(s_short / 1e9) == 103
    assert round((long - s_long) / 1e9) == round((short - s_short) / 1e9) == 62


def test_q18():
    (p5, p50, p95), low, high = est.cost_interval(6.3e24)
    assert round(low / 1e6, 1) == 5.5 and round(high / 1e6) == 21
    assert round(p50 / 1e6, 1) == 11.1 and round(p5 / 1e6, 1) == 7.2 and round(p95 / 1e6, 1) == 16.5
    assert [round(x, 2) for x in (3.0 / 1.5, 0.5 / 0.3, 1.2 / 1.05)] == [2.0, 1.67, 1.14]


def test_q19():
    toks = 1e6 * 8 * 1000
    gen = toks / 1371 / 3600
    fwd = 2 * 2 * 70e9 * toks / EFF / 3600
    upd = 6 * 70e9 * toks / EFF / 3600
    assert toks == 8e9 and round(gen, -1) == 1620 and round(fwd, -1) == 1560 and round(upd, -1) == 2330
    assert round(gen + fwd + upd, -2) == 5500 and round(2 * (gen + fwd + upd), -3) == 11_000


def test_q20():
    big = per_m(1371.4285714285713)
    tps, step = est.tokens_per_s_decode(26e9, 1, 64)
    small = per_m(tps)
    assert round(big, 2) == 0.68 and round(step * 1e3, 1) == 8.7 and round(tps) == 7385 and round(small, 2) == 0.13
    assert round(big - small, 2) == 0.55 and round((big - small) * 80_000, -3) == 44_000
    assert round(500_000 / ((big - small) * 80_000)) == 11


def test_q21():
    avail = 2000 * 1e15 * 20 * 86_400
    assert round(avail / 1e24, 1) == 3.5 and round(100 * 6.3e24 / avail) == 182
    assert round(6.3e24 / (EFF * 20 * 86_400), -2) == 9100
    assert round(0.4 * avail / (6 * 70e9) / 1e12, 1) == 3.3 and round(0.4 * avail / (6 * 15e12) / 1e9) == 15


def test_q22():
    assert est.train_flops(50e9, 15e12) == 4.5e24 and est.train_flops(400e9, 15e12) == 3.6e25
    assert 400e9 * 16 / 1e12 == 6.4 and 400e9 * 16 / 64e9 == 100 and est.train_flops(400e9, 15e12) / 4.5e24 == 8


def test_q23():
    tps, _ = est.tokens_per_s_decode(26e9, 1, 64)
    tps2, _ = est.tokens_per_s_decode(26e9, 1, 128)
    assert round(tps) == 7385 and round(tps2, -1) == 14_770 and round(per_m(tps2), 2) == 0.06
    assert round(2 * 13e9 * 128 / 1e15 * 1e3, 1) == 3.3 and 80 - 26 == 54
    kv = 2 * 40 * 5120 * 2
    assert kv == 819_200 and round(54e9 / kv, -3) == 66_000 and round(54e9 / kv / 128, -2) == 500


def test_q24():
    f = 6 * 7e9 * 2e12
    assert f == 8.4e22 and round(f / (256 * EFF) / 86_400, 1) == 9.5 and round(f / EFF / 3600, -3) == 58_000
    assert round(f / EFF / 3600 * 2, -3) == 117_000
    tps, step = est.tokens_per_s_decode(14e9, 1, 64)
    assert round(step * 1e3, 1) == 4.7 and round(tps, -2) == 13_700
    assert round(5e9 / 86_400, -2) == 57_900 and round(2.5 * 5e9 / 86_400, -3) == 145_000
    assert round(2.5 * 5e9 / 86_400 / tps, 1) == 10.5 and round(11 * 8760 * 2, -4) == 190_000
    assert round(f / EFF / 3600 * 2 + 11 * 8760 * 2, -4) == 310_000


def test_q25():
    tps, _ = est.tokens_per_s_decode(140e9, 4, 64)
    assert round(8 / (tps * 3600) * 1e6, 2) == 0.41 and round(8 / (tps * 3600 * 0.6) * 1e6, 2) == 0.68
    assert 2 * 8 * 24 == 384 and 384 / 3 == 128 and round(2 * tps * 86_400 * 0.6 / 1e6, -1) == 570
