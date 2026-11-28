"""Every number printed in the answers of Book 21, chapter 12: roofline and traffic arithmetic, occupancy and memory
counts from lab.gpusim (counts, never times), float formats read from torch, and seeded simulations of rounding."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))
sys.path.insert(0, str(HERE.parents[2] / "code"))

import iv_hardware as h  # noqa: E402
import iv_kernels as k  # noqa: E402


def test_q1():
    intensity, nbytes, t = h.layernorm()
    assert intensity == 2.0 and round(nbytes / 1e6) == 134 and round(t * 1e6) == 42 and h.RIDGE == 312.5
    assert round(8 * 8192 * 4096 / h.PEAK * 1e6, 2) == 0.27 and round(t / (8 * 8192 * 4096 / h.PEAK), -1) == 160


def test_q2():
    assert round(h.linear_intensity(1), 1) == 1.0 and round(h.linear_intensity(16), 1) == 15.9
    assert round(h.ridge_rows()) == 369 and round(h.linear_intensity(1e9)) == 2048


def test_q3():
    s_bytes, qk, soft = h.scores()
    assert round(s_bytes / 1e9, 2) == 1.07 and round(soft * 1e3, 2) == 0.67 and round(qk * 1e3, 2) == 0.14
    assert round(soft / qk) == 5
    qk_bytes, qk_roof, soft_roof = h.scores_roofline()
    assert round(qk_bytes / 1e9, 2) == 1.14 and round(qk_roof * 1e3, 2) == 0.36 and round(soft_roof / qk_roof) == 2
    assert round((qk_roof + soft_roof) * 1e3, 1) == 1.0 and round((qk_roof + soft_roof) / qk, 1) == 7.5


def test_q4():
    t, mm, unfused, fused = h.epilogue()
    assert round(t / 1e6) == 268 and round(mm * 1e3, 2) == 1.10 and round((unfused - fused) * 1e3, 2) == 0.34


def test_q5():
    intensity, nbytes, t = h.adam()
    assert round(intensity, 2) == 0.54 and nbytes == 196e9 and round(t * 1e3) == 61 and round(h.RIDGE / intensity) == 583


def test_q6():
    r = h.ranking()
    assert r["RMSNorm"] == 1.5 and round(r["QK^T, scores written"]) == 120
    assert round(r["MLP up-projection"], -1) == 2340 and round(r["output projection, vocabulary"], -1) == 2670
    assert [n for n, v in r.items() if v < h.RIDGE] == ["embedding lookup", "RMSNorm", "QK^T, scores written"]


def test_q7():
    inside, outside = h.time_outside()
    assert round(inside, 2) == 0.42 and round(outside, 2) == 0.58
    total = 1 / 0.35
    assert round((0.95 / 0.8 - 0.95 / 0.9) / total, 3) == 0.046 and round((total - 0.95 / 0.8) / 2 / total, 2) == 0.29


def test_q8():
    c = k.run_transpose(k.transpose_naive)
    assert (c.global_load_sectors, c.global_store_sectors, c.global_load_requests) == (512, 4096, 128)
    assert round(1 / c.global_efficiency, 1) == 4.5 and round(c.global_efficiency, 2) == 0.22


def test_q9():
    tiled, padded = k.run_transpose(k.transpose_tiled), k.run_transpose(k.transpose_padded)
    assert tiled.global_store_sectors == tiled.global_load_sectors == 512
    assert (tiled.bank_conflicts, tiled.shared_wavefronts) == (3968, 4224) and 31 * 128 == 3968
    assert (padded.bank_conflicts, padded.shared_wavefronts) == (0, 256)


def test_q10():
    a, b = h.occ(), h.occ(regs=64)
    assert a["occupancy"] == 0.25 and a["limiter"] == "registers" and a["by"]["shared"] == 3 and a["by"]["threads"] == 8
    assert b["occupancy"] == 0.375 and b["limiter"] == "shared" and b["by"]["registers"] == 4


def test_q11():
    n, launch, floor = h.launches()
    assert n == 1440 and round(launch * 1e3, 1) == 5.8 and round(floor * 1e6) == 625 and round(launch / floor) == 9
    assert round(launch / (70e9 * 2 / h.BW), 2) == 0.13


def test_q12():
    counts = [k.run_sum(f) for f in (k.sum_atomic, k.sum_warp, k.sum_block)]
    assert [c.atomics for c in counts] == [4096, 128, 16] and counts[2].barriers == 16
    assert counts[1].shuffles == 128 * 5 and 2**20 // 32 == 32768 and 2**20 // 256 == 4096


def test_q13():
    assert h.waves(220) == (2, 0.55) and h.waves(200) == (1, 1.0) and h.waves(2000) == (10, 1.0)


def test_q14():
    std, fused, ratio, scores = h.attention_traffic()
    assert round(std / 1e6) == 537 and round(fused / 1e6) == 273 and round(ratio, 2) == 0.51
    assert round(64 * 2 * 8192 * 128 * 2 / 1e6) == 268 and round(h.attention_traffic(br=256)[2], 2) == 0.26
    assert round(scores / 1e9, 1) == 4.3


def test_q15():
    kib = {(br, bc): h.tile_bytes(br, bc) / 1024 for br, bc in ((128, 128), (128, 64), (64, 64))}
    assert kib == {(128, 128): 160, (128, 64): 96, (64, 64): 64}


def test_q16():
    extra, stored, lse = h.recompute()
    assert round(extra, 2) == 0.17 and round(stored / 1e9) == 206 and round(lse / 1e6) == 50


def test_q17():
    used, split = h.split_kv()
    assert used == 0.32 and split == 1.0 and 32 * 8 == 256


def test_q18():
    full, block = h.logits()
    assert round(full / 1e9, 1) == 4.2 and round(block / 1e6) == 524 and full / block == 8


def test_q19():
    assert h.tile_intensity() == 128 < h.RIDGE < h.tile_intensity(group=4) == 512


def test_q20():
    t = h.format_table()
    assert t["float16"][:2] == (65504.0, 2.0**-14) and t["float8 E4M3"][:2] == (448.0, 2.0**-6)
    assert t["float8 E5M2"][:2] == (57344.0, 2.0**-14) and round(t["bfloat16"][0] / 1e38, 1) == 3.4
    assert round(t["bfloat16"][1] * 1e38, 1) == 1.2
    assert (h.ulp(1000, 10), h.ulp(1000, 7), h.ulp(1000, 2)) == (0.5, 4.0, 128.0)
    one_k = torch.tensor(1000.0)
    assert float(one_k.to(torch.float16)) == float(one_k.to(torch.bfloat16)) == 1000.0
    assert float(one_k.to(torch.float8_e5m2)) == 1024.0


def test_q21():
    rtn, mean, sd = h.stochastic()
    assert rtn == 1.0 and round(mean, 2) == 2.00 and round(sd, 3) == 0.083 and round(1e-3 / 2**-7, 3) == 0.128


def test_q22():
    b2, b1, eps16, g2_16, _ = h.adam_low_precision()
    assert b2 == 1.0 and round(b1, 3) == 0.898
    survive = [float(torch.tensor(b, dtype=torch.bfloat16)) for b in (0.99, 0.995, 0.999)]
    assert survive[2] == 1.0 and survive[0] != 1.0
    assert float(torch.tensor(256.0 + 1.0, dtype=torch.bfloat16)) == 256.0  # an addition 1/256 of the moment is lost


def test_q23():
    s, lost, over, sat = h.fp8_scale()
    assert s == 22.4 and round(lost * 1e5, 1) == 4.4 and round(over) == 1344 and sat == 448.0


def test_q24():
    v, mx = h.fp16_overflow()
    assert v == float("inf") and mx == 65504.0


def test_q25():
    reduced, f32 = h.tf32_error()
    assert round(reduced * 1e4) == 2 and round(f32 * 1e7) == 2


def test_q26():
    moved, t_c, t_m, intensity = h.gemm_traffic()
    assert round(moved / 1e9, 1) == 17.3 and round(t_m * 1e3, 1) == 5.4 and round(t_c * 1e3, 1) == 1.1
    assert intensity == 64 and round(h.gemm_traffic(bm=256)[3]) == 85 and round(3 * 8192**2 * 2 / 1e9, 1) == 0.4


def test_q27():
    assert round(h.dequant(), 2) == 0.39 and round(h.dequant(m_tile=128), 2) == 0.20


def test_q28():
    n2, w2 = h.buckets()
    n256, w256 = h.buckets(kind="step")
    assert (n2, n256) == (13, 16) and round(w2, 2) == 0.33 and round(w256, 3) == 0.062
    assert round(((1 + w2) - (1 + w256)) / (1 + w2), 1) == 0.2
    assert round(100 * w2 / (1 + w2), 1) == 25.0 and round(100 * w256 / (1 + w256), 1) == 5.9


def test_q29():
    times, unfused, mfu_u = h.layer(fused=False)
    times_f, fused, mfu_f = h.layer()
    assert round(unfused * 1e3, 1) == 25.8 and round(mfu_u, 2) == 0.55
    assert round(fused * 1e3, 1) == 14.6 and round(mfu_f, 2) == 0.98
    mm = sum(times_f[n] for n in ("QKV", "out proj", "MLP up", "MLP down"))
    assert round(mm * 1e3, 1) == 13.2 and round(times["attention"] * 1e3, 1) == 11.1
    assert round(times["attention"] / unfused, 2) == 0.43
    ew_u = sum(times[n] for n in ("norm 1", "norm 2", "residual 1", "residual 2", "GELU"))
    ew_f = sum(times_f[n] for n in ("norm 1", "norm 2", "residual 1", "residual 2"))
    assert round(ew_u * 1e3, 1) == 1.5 and round(ew_f * 1e3, 2) == 0.34
    assert round(35.4e9 / 3.2e12 * 1e3, 1) == 11.1


def test_q30():
    new_share, step, speedup, value = h.custom_kernel()
    assert round(new_share, 2) == 0.08 and round(step, 2) == 0.90 and round(speedup, 2) == 0.11
    assert round(value, -3) == 200_000 and round(h.custom_kernel(bw_new=0.8)[1], 2) == 0.91
