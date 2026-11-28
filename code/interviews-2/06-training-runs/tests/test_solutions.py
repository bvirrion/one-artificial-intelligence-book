"""Every number printed in the answers to Book 21, chapter 6 (Training Runs): plateaus of the corpus, seeded tiny
runs resumed two ways, a gradient noise scale, and the numerics of bfloat16 weights, sums and losses."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_runs as rn  # noqa: E402

NONNUMERIC = {
    3: "what a gap between two held-out losses can mean: reasoning",
    27: "the causes of a gap between planned and counted tokens: reasoning",
    28: "ranking the explanations of a spike from its signs: reasoning",
    30: "a design of the logs: reasoning",
}


def test_q1():
    top, uni, bi = rn.plateaus()
    assert round(top, 2) == 6.24 and round(uni, 3) == 5.289 and round(bi, 3) == 3.641


def test_q2():
    assert 2.5 / math.sqrt(1e6) == 0.0025 and round((2.5 / 0.02) ** 2) == 15_625 and round(0.02 / 0.0025) == 8
    assert round((2.5 / 0.02) ** 2, -3) == 16_000  # about 15,000 units


def test_q4():
    assert round(1e-4 * 30**2, 2) == 0.09 and round(1e-4 * 50**2, 2) == 0.25


def test_q5():
    assert 7e9 * 14 == 98e9 and 98e9 / 2e9 == 49 and round(100 * 49 / 1800, 1) == 2.7 and 7e9 * 12 == 84e9
    assert 7e9 * 2 == 14e9


def test_q6():
    t = 10_000 * 4_194_304
    assert round(t / 1e10, 2) == 4.19 and round(100 * t / 2e12, 1) == 2.1


def test_q7():
    w = rn.bf16_round(0.02)
    assert round(w, 6) == 0.020020 and 2**-13 == 0.0001220703125
    after = rn.bf16_update(0.02, 3e-4)
    assert round(after, 6) == 0.019775 and round(w - after, 8) == 0.00024414
    assert rn.bf16_update(0.02, 3e-5) == w
    assert round(3e-4 / 2**-13, 2) == 2.46 and round(100 * (3e-4 - 2 * 2**-13) / 3e-4) == 19 and 2**16 == 65_536


def test_q8():
    assert round(0.2 * 1.20 + 0.8 * 2.60, 3) == 2.320 and round(0.2 * 1.35 + 0.8 * 2.56, 3) == 2.318


def test_q9():
    t = 50_000 * 2**21 + 10_000 * 2**22
    assert round(t / 1e11, 2) == 1.47 and round(2**22 / 1e6, 2) == 4.19 and round(2**21 / 1e6, 2) == 2.10


def test_q10():
    assert torch.isnan(rn.masked_row()).all()
    finite = torch.softmax(torch.full((1, 4), torch.finfo(torch.float32).min), -1)
    assert torch.allclose(finite, torch.full((1, 4), 0.25))
    assert math.isnan(0 * float("nan"))


def test_q11():
    got = [round(rn.softmax_entropy(s), 2) for s in (1, 3, 10, 30)]
    assert got == [3.69, 1.82, 0.46, 0.14] and round(math.log(64), 2) == 4.16


def test_q12():
    assert round(math.log(2.5) / 0.5, 2) == 1.83 and round(100 * (1 - norm.cdf(math.log(2.5) / 0.5)), 1) == 3.3
    assert round(math.log(1.25) / 0.5, 2) == 0.45 and round(100 * (1 - norm.cdf(math.log(1.25) / 0.5)), 1) == 32.8


def test_q13():
    assert round(2 * (0.6 / 0.003) ** 2) == 80_000 and round((0.05 / 0.003) ** 2) == 278


def test_q14():
    got = [rn.bf16_ce_error(s) for s in (1, 10, 30)]
    assert round(got[0], 4) == 0.0012 and round(got[1], 3) == 0.037 and round(got[2], 3) == 0.128
    mean, sd = rn.bf16_ce_bias(10)
    assert round(mean, 4) == -0.0015 and round(sd, 3) == 0.048


def test_q15():
    assert rn.bf16_running_sum([2.3] * 1000) == 1024.0 and rn.bf16_running_sum([2.3] * 100_000) == 1024.0
    assert 1024 / 1000 == 1.024
    path = rn.bf16_sum_path()
    assert float(torch.tensor(2.3, dtype=torch.bfloat16)) == 2.296875 and path[99] == 220.0
    assert path.index(1024.0) + 1 == 374 and round(2.3 * 374) == 860


def test_q16():
    tau = math.sqrt(2 * 49 * 21_600)
    assert round(tau) == 1455 and round(tau / 60) == 24
    assert round(100 * 49 / tau, 1) == 3.4 and round(100 * tau / (2 * 21_600), 1) == 3.4
    assert round(100 * (49 / tau + tau / 43_200), 1) == 6.7
    t5 = math.sqrt(2 * 5 * 21_600)
    assert t5 < 480 and round(100 * 2 * 5 / t5, 1) == 2.2


def test_q17():
    p5, p4 = 1 - norm.cdf(5), 1 - norm.cdf(4)
    assert round(p5 * 1e7, 1) == 2.9 and round(p5 * 5e5, 2) == 0.14
    assert round(p4 * 1e5, 1) == 3.2 and round(p4 * 5e5) == 16


def test_q18():
    excess = 0.05 / 0.75
    assert round(excess, 3) == 0.067 and round(excess / 4, 3) == 0.017


def test_q19():
    assert round(0.93 * 4_194_304) == 3_900_703 and round(0.07 * 4_194_304) == 293_601
    assert round(500_000 * 0.07 * 4_194_304 / 1e11, 2) == 1.47


@pytest.mark.reference
def test_q20():
    base = np.array(rn.get("base")["loss"])
    exact = np.array(rn.get("exact")["loss"])
    reseed = np.array(rn.get("reseed")["loss"])
    assert np.array_equal(base, exact)
    assert round(reseed[80] - base[80], 3) == 0.087
    assert round(rn.mean(reseed, 120, 160) - rn.mean(base, 120, 160), 3) == 0.006
    assert round(rn.sd(base, 120, 160), 3) == 0.058


@pytest.mark.reference
def test_q21():
    g = rn.grad_sq_norms(rn.get("base")["model"], draws=16)
    assert round(g[16], 3) == 0.453 and round(g[128], 3) == 0.118
    g2, trs, b = rn.noise_scale(g[16], g[128])
    assert round(g2, 3) == 0.070 and round(trs, 2) == 6.13 and round(b) == 87 and round(b * 64, -2) == 5600
    assert round(1 / 16 - 1 / 128, 4) == 0.0547


def test_q22():
    g = math.sqrt(0.3**2 + 0.2**2 + 5.0**2)
    assert round(g, 2) == 5.01 and round(1 / g, 2) == 0.20


def test_q23():
    got = [rn.bf16_ce_error(10, offset=o) for o in (0, 40, 200)]
    assert round(got[0], 3) == 0.037 and round(got[1], 3) == 0.116 and round(got[2], 3) == 0.310
    assert rn.bf16_round(40.2) - rn.bf16_round(40.0) == 0.25 and rn.bf16_round(200.4) == 200.0
    mean, _ = rn.bf16_ce_bias(10, offset=200)
    assert round(mean, 3) == 0.013


def test_q24():
    assert round(0.2 * 1.2 + 0.8 * 2.6, 2) == 2.32 and 200 / 1000 == 0.2


def test_q25():
    assert rn.bf16_update(1.0, 3e-4) == 1.0 and 2**-8 == 0.00390625 and 2**-7 == 0.0078125
    assert round(3e-4 / 2**-8, 3) == 0.077 and rn.bf16_update(0.02, 3e-4) != rn.bf16_round(0.02)


def test_q26():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(10**6).astype(np.float32) + np.float32(2.3)
    seq = float(np.cumsum(x, dtype=np.float32)[-1])
    tree = float(x.sum(dtype=np.float32))
    exact = float(np.sum(x.astype(np.float64)))
    assert seq == 2_300_999.0 and tree == 2_300_998.5 and round(exact, 2) == 2_300_998.52
    assert round((seq - tree) / exact * 1e7, 1) == 2.2


def test_q29():
    assert round(120_000 * 4_194_304 / 1e11, 1) == 5.0
    assert round(0.15 * (0.75**-0.3 - 1), 3) == 0.014 and round(0.15 * (0.93**-0.3 - 1), 4) == 0.0033
    assert round((80_000 * 4_194_304 + 20_000 * 2 * 4_194_304) / 1e11, 1) == 5.0  # replay ends near step 220,000
    assert round(0.014 + 0.0033, 3) == 0.017
