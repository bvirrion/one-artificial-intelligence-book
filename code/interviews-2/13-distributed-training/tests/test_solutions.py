"""Every number printed in the answers to Book 21, chapter 13 (Distributed Training): collective bytes and the
latency-bandwidth model, sharding memory, pipeline bubbles and balance, tensor, expert and ring-attention traffic,
failures and checkpoint overheads with lab.clustersim, stragglers and backup workers, the steps-and-tokens law,
utilisation budgets and reduction-order arithmetic."""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_dist as dt  # noqa: E402
from lab import clustersim as cs  # noqa: E402

NONNUMERIC = {}
M16 = 50_000 / 16_384
C = 84 / 3600


def test_q1():
    assert round(dt.ring_bytes(14e9, 64) / 1e9, 1) == 27.6 and round(dt.ring_bytes(14e9, 64) / 50e9, 2) == 0.55
    assert round(dt.ring_bytes(14e9, 1024) / 1e9, 1) == 28.0


def test_q2():
    assert round(3 * 63 / 64 * 14, 1) == 41.3 and round(41.34 / 27.56, 1) == 1.5
    m = dt.zero_memory(7e9, 64)
    assert m["ddp"] / 1e9 == 112 and m["stage 3"] / 1e9 == 1.75


def test_q3():
    m = {k: round(v / 1e9, 1) for k, v in dt.zero_memory(3e10, 64).items()}
    assert m == {"ddp": 480.0, "stage 1": 125.6, "stage 2": 66.6, "stage 3": 7.5}
    assert round(80 - 7.5) == 72 and round(80 - 66.6) == 13  # room left on an 80 GB accelerator


def test_q4():
    assert [round(100 * dt.bubble(8, m), 1) for m in (32, 128)] == [17.9, 5.2] and round(100 * dt.bubble(8, 32, 4), 1) == 5.2


def test_q5():
    m = dt.mtbf_job(16_384, 50_000)
    assert round(m, 2) == 3.05 and round(24 / m, 1) == 7.9 and round(100 * math.exp(-2 / m)) == 52


def test_q6():
    assert dt.checkpoint_bytes(3e10) / 1e9 == 420 and 420 / 50 == 8.4 and 420 / 5 == 84 and 3e10 * 2 / 1e9 == 60


def test_q7():
    assert round(100 * (1 - (1 - 1e-4) ** 4096), 1) == 33.6 and round(0.336 * 0.5, 2) == 0.17 and round(4096e-4, 2) == 0.41


def test_q8():
    assert 14e9 / 25e6 == 560 and round(2 * 63 * 5e-6 * 1e3, 2) == 0.63 and round(560 * 2 * 63 * 5e-6, 2) == 0.35
    assert round(140 * 2 * 63 * 5e-6, 2) == 0.09 and round(dt.ring_bytes(0.1e9, 64) / 50e9 * 1e3) == 4


def test_q9():
    flat, hier = dt.hierarchical(14e9, 8, 8, 300e9, 50e9)
    assert round(flat, 2) == 0.55 and round(hier, 2) == 0.14 and round(flat / hier, 1) == 3.9
    assert round(2 * 7 / 8 * 14 / 300, 3) == 0.082 and round(2 * 7 / 8 * 1.75 / 50, 3) == 0.061


def test_q10():
    act = 8192 * 8192 * 2
    assert round(act / 1e6) == 134 and round(2 * 7 / 8 * act / 1e6) == 235 and round(4 * 80 * 2 * 7 / 8 * act / 1e9) == 75
    assert round(75.16 / 300, 2) == 0.25 and round(75.16 / 50, 1) == 1.5
    assert round(12 * 8192**2 * 80 / 1e9) == 64 and round(6 * 12 * 8192**2 * 80 * 8192 / 8 / 1e14, 1) == 4.0
    assert round(6 * 12 * 8192**2 * 80 * 8192 / 8 / 400e12, 1) == 1.0  # at 400 TFLOP/s per rank


def test_q11():
    assert round(8192 * 2 * 4096 * 2 * 63 / 64 / 1e6) == 132


def test_q12():
    comp, xfer = 4 * 16384**2 * 8192 / 4e14, 2 * 16384 * 1024 * 2 / 50e9
    assert round(4 * 16384**2 * 8192 / 1e12, 1) == 8.8 and round(comp * 1e3) == 22 and round(xfer * 1e3, 1) == 1.3
    assert round(2 * 16384 * 1024 * 2 / 1e6) == 67 and round(comp / xfer) == 16 and 8192 * 50e9 / (4e14 * 1024) == 1e-3


def test_q13():
    step, lost = dt.stragglers()
    assert round(step, 2) == 1.11 and round(100 * lost, 1) == 9.8 and round((step - 1) / 0.03, 2) == 3.63


def test_q14():
    assert round(100 * dt.bubble(8, 64), 1) == 9.9 and round(100 * dt.bubble(4, 32), 1) == 8.6


def test_q15():
    assert 32 * 2 == 64 and 8 * 2 == 16


def test_q16():
    assert round(420 / 1024, 2) == 0.41 and round(420 / 1024 / 25 * 1e3) == 16 and 420 / 5 == 84


def test_q17():
    assert [dt.critical_batch(b, 2e6) for b in (0.5e6, 2e6, 8e6)] == [(5.0, 1.25), (2.0, 2.0), (1.25, 5.0)]


def test_q18():
    tau, approx, _ = dt.overheads(C, M16, 0.25)
    assert round(tau, 3) == 0.377 and round(tau * 60, 1) == 22.6 and round(100 * approx, 1) == 20.6
    assert [round(100 * x, 1) for x in (C / tau, tau / 2 / M16, 0.25 / M16)] == [6.2, 6.2, 8.2]
    short = dt.overheads(C, M16, 5 / 60)[1]
    fast = dt.overheads(C / 10, M16, 0.25)[1]
    both = dt.overheads(C / 10, M16, 5 / 60)[1]
    assert [round(100 * x, 1) for x in (fast, short, both)] == [12.1, 15.1, 6.6]
    assert round(100 * math.sqrt(2 * C / M16), 1) == 12.4 and round(100 * math.sqrt(2 * C / 10 / M16), 1) == 3.9
    assert round(math.sqrt(0.1), 2) == 0.32 and round(100 * 5 / 60 / M16, 1) == 2.7 and round(8.19 / 12.1, 2) == 0.68


def test_q19():
    assert round(100 * dt.mfu(3e10, 4 * 2**20, 2.0, 1024, 1e15), 1) == 36.9
    assert round(100 * dt.mfu(3e10, 4 * 2**20, 2.0, 1024, 1e15, 8), 1) == 49.2


def test_q20():
    b = dt.simulated_breakdown()
    assert round(100 * b["overhead"], 1) == 22.8 and round(100 * cs.exact_overhead(*dt.overheads(C, M16, 0.25)[:1], C, M16, 0.25), 1) == 22.8
    assert [round(b[k]) for k in ("saving", "redone", "restarting")] == [62, 74, 93] and b["stops"] == 371
    assert round(b["saving"] + b["redone"] + b["restarting"]) == 228
    a = dt.simulated_breakdown(save=8.4 / 3600)
    assert round(100 * a["overhead"], 1) == 12.7 and round(math.sqrt(2 * 8.4 / 3600 * M16) * 60, 1) == 7.2
    assert round(a["restarting"]) == 86 and round(100 * a["overhead"]) == 13


def test_q21():
    loc = 4 / 3600
    per = math.sqrt(2 * loc * M16)
    assert round(per * 60, 1) == 4.9
    out = {(h, k): dt.simulated_breakdown(hard=h, policy=cs.two_level(per, k), local=loc)["overhead"]
           for h in (1.0, 0.3) for k in (4, 8)}
    assert [round(100 * out[(1.0, k)], 1) for k in (4, 8)] == [24.5, 26.7]
    assert [round(100 * out[(0.3, k)], 1) for k in (4, 8)] == [20.5, 18.6]


def test_q22():
    uni, top = dt.moe_drops()
    assert top == 1.0 and round(100 * uni[1.0], 1) == 1.7 and uni[1.25] == 0 and uni[2.0] == 0
    sk, top = dt.moe_drops(skew=0.5)
    assert round(top, 1) == 2.3 and [round(100 * sk[f], 1) for f in (1.0, 1.25, 2.0)] == [18.6, 10.9, 0.9]
    assert round(math.sqrt(32768 / 64 * 63 / 64)) == 22 and 32768 // 64 == 512


def test_q23():
    ref, out = dt.reduction_orders()
    _, s32, e32 = out["float32"]
    _, s16, e16 = out["bfloat16"]
    assert round(s32 * 1e7) == 7 and e32 < 1.05e-6 and round(100 * s16, 1) == 4.8 and round(100 * e16, 1) == 5.8
    ref, tree = dt.tree_sum_bf16()
    assert [round(100 * abs(tree[r] - ref) / ref, 2) for r in (8, 64)] == [0.29, 0.05]
    w = dt.world_size_fp32()
    assert w[8] != w[64] and round(abs(w[8] - w[64]) / ref * 1e8) == 7
    assert 0.95e-6 < e32 < 1.05e-6  # about 1e-6


def test_q24():
    assert round(dt.straggler_mix(pause_p=0), 3) == 1.109 and round(dt.straggler_mix(), 3) == 1.239
    assert round(dt.straggler_mix(drop=41), 3) == 1.070 and round(dt.straggler_mix(drop=41, pause_p=0), 3) == 1.070
    assert round(1.109 - 1.070, 3) == 0.039 and round(0.070 / 0.109, 2) == 0.64  # about a third recovered


def test_q25():
    assert dt.pipeline_step([10] * 7 + [13], 32) == 507 and round(dt.pipeline_step([83 / 8] * 8, 32)) == 405
    assert round(100 * (507 / 404.625 - 1)) == 25 and dt.pipeline_step([11, 11, 11, 10, 10, 10, 10, 7 + 3], 32) == 429
    assert round(100 * (429 / 404.625 - 1)) == 6 and 3 * 11 + 4 * 10 + 7 == 80


def test_q26():
    m = dt.mtbf_job(32_768, 50_000)
    assert round(m, 2) == 1.53 and round(24 / m) == 16
    e16, e32 = dt.overheads(C, M16, 0.25)[2], dt.overheads(C, m, 0.25)[2]
    assert round(100 * e16, 1) == 22.8 and round(100 * e32, 1) == 39.4 and round(2 * (1 + e16) / (1 + e32), 2) == 1.76
    assert round(100 * dt.simulated_breakdown(gpus=32_768)["overhead"], 1) == 40.4
    assert round(dt.overheads(C, m, 0.25)[0] * 60) == 16 and round(100 * 0.25 / m) == 16
    f16, f32 = dt.overheads(8.4 / 3600, M16, 5 / 60)[2], dt.overheads(8.4 / 3600, m, 5 / 60)[2]
    assert round(100 * f16, 1) == 6.9 and round(100 * f32, 1) == 11.5 and round(2 * (1 + f16) / (1 + f32), 2) == 1.92


def test_q27():
    ideal = 6 * 3e10 * 4 * 2**20 / 1.024e18
    recompute = ideal / 3
    pipe = 2.0 - 0.12
    compute = pipe * (1 - dt.bubble(8, 64))
    assert round(ideal, 2) == 0.74 and round(recompute, 2) == 0.25 and round(pipe, 2) == 1.88 and round(compute, 2) == 1.69
    assert round(100 * (ideal + recompute) / compute) == 58 and round(compute - ideal - recompute, 2) == 0.71
    assert round(pipe - compute, 2) == 0.19 and round(ideal + recompute, 2) == 0.98


def test_q28():
    s4, e4 = dt.critical_batch(4e6, 2e6)
    s16, e16 = dt.critical_batch(16e6, 2e6)
    assert (s4, e4, s16, e16) == (1.5, 3.0, 1.125, 9.0) and 1 - s16 / s4 == 0.25 and e16 / e4 == 3 and 4 * 0.75 == 3


def test_q29():
    assert round(3e10 / 8 * (2 + 14 / 512) / 1e9, 1) == 7.6 and 3e10 / 8 == 3.75e9
    rate = 4096 * 1e15 * 0.4 / (6 * 3e10)
    tau, _, exact = dt.overheads(10 / 3600, 50_000 / 4096, 0.25)
    assert round(rate / 1e6, 1) == 9.1 and round(50_000 / 4096, 1) == 12.2 and round(tau * 60, 1) == 15.6
    assert round(100 * exact, 1) == 4.3 and round(100 * 0.25 / (50_000 / 4096), 1) == 2.0
    assert round(rate * 30 * 86_400 / (1 + exact) / 1e12, 1) == 22.6 and round(8 * 2**20 / rate, 1) == 0.9
    assert round(2 * 511 / 512 * 7.5 / 50, 1) == 0.3 and 8 * 2**20 / 512 / 4096 == 4


def test_q30():
    b1, b4 = dt.bubble(8, 64), dt.bubble(8, 16)
    f1 = dt.overheads(C, 50_000 / 1024, 0.25)[2]
    f4 = dt.overheads(C, 50_000 / 4096, 0.25)[2]
    ratio = 4 * (1 - b4) / (1 - b1) * (1 + f1) / (1 + f4) * (1 + 3.245 * 0.03) / (1 + 3.627 * 0.03)
    assert round(100 * b4, 1) == 30.4 and round((1 - b4) / (1 - b1), 2) == 0.77
    assert round(100 * f1, 1) == 3.7 and round(100 * f4, 1) == 8.6 and round((1 + f1) / (1 + f4), 2) == 0.95
    assert round(ratio, 1) == 2.9
