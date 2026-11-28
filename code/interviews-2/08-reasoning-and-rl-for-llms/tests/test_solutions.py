"""Every number printed in the answers to Book 21, chapter 8 (Reasoning and RL for Language Models): pass at k over
mixtures, majority and plurality votes, group-relative advantages, rollout and grading time, staleness, sharpening,
a planted verifier exploit, best-of-k through a noisy checker, adaptive budgets, majority as a reward and the noise
of a benchmark's pass at 1."""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_reason as rs  # noqa: E402

NONNUMERIC: dict[int, str] = {}


def test_q1():
    mix = [0.6] * 50 + [0.02] * 50
    assert round(rs.pass_at_k(mix, 1), 2) == 0.31 and round(rs.pass_at_k(mix, 10), 3) == 0.591
    assert round(1 - 0.98**10, 3) == 0.183 and round(1 - 0.69**10, 3) == 0.976


def test_q2():
    assert round(rs.majority_binary(0.6, 5), 3) == 0.683 and round(rs.majority_binary(0.6, 25), 3) == 0.846
    assert round(rs.majority_binary(0.45, 5), 3) == 0.407 and round(rs.majority_binary(0.45, 25), 3) == 0.306


def test_q3():
    reason, direct = 8 * 4000 * 2 * 7e10, 200 * 2 * 7e11
    assert round(reason / 1e15, 1) == 4.5 and direct == 2.8e14 and round(reason / direct) == 16
    assert 4000 * 2 * 7e10 == 5.6e14


def test_q4():
    assert round(100 * 0.014 / 0.314, 1) == 4.5 and round(100 * 0.95 * 0.02 / (0.05 + 0.019), 1) == 27.5


def test_q5():
    a = rs.group_advantages([1, 0, 0, 0])
    b = rs.group_advantages([1, 1, 1, 0])
    assert [round(x, 2) for x in a] == [1.73, -0.58, -0.58, -0.58] and [round(x, 2) for x in b] == [0.58] * 3 + [-1.73]
    assert round(math.sqrt(0.25 * 0.75), 3) == 0.433
    assert list(rs.group_advantages([0, 0, 0, 0], eps=1e-6)) == [0, 0, 0, 0]
    sample = np.std([1, 0, 0, 0], ddof=1)
    assert [round((x - 0.25) / sample, 2) for x in (1, 0)] == [1.5, -0.5]


def test_q6():
    assert round(100 * 0.6 * 0.94, 1) == 56.4 and round(100 * 0.6 * 0.06, 1) == 3.6


def test_q7():
    assert round(512 * 8 * 2000 / (8 * 20_000)) == 51 and 16_000 / 40 == 400


def test_q8():
    assert round(rs.plurality(0.3, [0.7 / 20] * 20, 16), 3) == 0.867
    assert round(rs.plurality(0.3, [0.4] + [0.3 / 20] * 20, 16), 3) == 0.315
    assert round(16 * 0.3, 1) == 4.8 and round(16 * 0.035, 2) == 0.56 and round(16 * 0.4, 1) == 6.4


def test_q9():
    assert round(1 - 0.5**4, 2) == 0.94 and round(1 - 0.8**11, 2) == 0.91 and round(11 * 0.1, 1) == 1.1
    assert round(100 * 0.7 * (1 - (1 - 0.2 / 0.7) ** 11), 1) == 68.3 and round(0.2 / 0.7, 3) == 0.286
    assert round(math.log(0.1) / math.log(0.5), 1) == 3.3 and round(math.log(0.1) / math.log(0.8), 1) == 10.3


def test_q10():
    assert round(0.7 * 0.8, 2) == 0.56


def test_q11():
    got = [round(rs.samples_per_useful_prompt(0.05, g)[0], 1) for g in (2, 4, 8, 16, 64)]
    assert got == [21.1, 21.6, 23.8, 28.6, 66.5]
    assert round(rs.samples_per_useful_prompt(0.5, 8)[0], 2) == 8.06
    assert round(rs.samples_per_useful_prompt(0.05, 8)[1], 3) == 0.337


def test_q12():
    assert round(0.2 + 0.8 * 0.1, 2) == 0.28 and 3 / 10 == 0.3


def test_q13():
    tok = 0.05 * math.sqrt(4)
    assert round(tok, 2) == 0.1 and round(tok * math.sqrt(2000), 1) == 4.5 and round(math.exp(4.47)) == 87
    assert round(math.exp(-0.2), 2) == 0.82 and round(math.exp(0.2), 2) == 1.22


def test_q14():
    mean, top, useful = rs.straggler()
    assert round(mean) == 2061 and top == 16_384 and round(100 * useful, 1) == 12.6
    assert round(1500 * math.exp(0.32)) == 2066
    z = math.log(16_384 / 1500) / 0.8
    tail = 0.5 * math.erfc(z / math.sqrt(2))
    assert round(z, 1) == 3.0 and round(tail, 4) == 0.0014 and round(4096 * tail) == 6


def test_q15():
    assert round(0.001 * 0.05 * 4000, 2) == 0.2 and round(0.001 * 0.05 * 8000, 2) == 0.4


def test_q16():
    assert round(6000 / 0.7) == 8571 and round(1500 / 0.65) == 2308 and round(6000 / 0.72) == 8333


def test_q17():
    assert round(100 * 0.95**8) == 66 and round(100 * 0.98**8) == 85


def test_q18():
    assert 4096 * 2 / 256 == 32
    loops = round(0.05 * 4096)
    work = (4096 - loops) * 2 + loops * 10
    assert loops == 205 and round(work / 256) == 38
    assert round(0.95 * 4096 * 2 + 0.05 * 4096 * 10) == 9830


def test_q19():
    assert round(1e6 / 90) == 11_111 and round(2e6 / 50) == 40_000 and round(4e6 / 20) == 200_000


def test_q20():
    p1, p64, q1, q64 = rs.sharpening()
    assert [round(x, 3) for x in (p1, p64, q1, q64)] == [0.602, 0.994, 0.632, 0.902]
    assert round(rs.sharpen(0.1, 3), 4) == 0.0014


def test_q21():
    out = rs.exploit_toy()
    assert round(100 * out[0][0], 1) == 4.7 and round(100 * out[-1][0], 1) == 94.8
    assert round(out[0][1], 2) == 0.34 and round(out[-1][1], 2) == 0.80
    assert round(out[0][2], 2) == 0.29 and round(out[-1][2], 3) == 0.004
    assert out[40][0] < 0.25 < out[60][0]
    assert round(0.3 + 0.7 * 0.02, 2) == 0.31
    p = out[-1][0]
    assert round(p, 3) == 0.948 and round((1 - p) * 0.314 + p * 0.8, 2) == 0.77 and round((1 - p) * 0.3, 3) == 0.016
    assert round(out[-1][1], 2) == 0.80 and round(out[-1][2], 3) == 0.004  # the last batch's sample means
    assert 1 / (1 + math.exp(3)) < 0.048 and 16 * 32 == 512


def test_q22():
    ks = (1, 4, 16, 64)
    assert [round(rs.best_of_k_verified(0.1, k), 3) for k in ks] == [0.090, 0.293, 0.601, 0.667]
    assert [round(rs.best_of_k_sim(0.1, k), 3) for k in ks] == [0.091, 0.294, 0.601, 0.667]
    assert [round(1 - 0.9**k, 3) for k in ks] == [0.1, 0.344, 0.815, 0.999]
    assert round(0.09 / 0.135, 3) == 0.667


def test_q23():
    one = rs.group_advantages([1] + [0] * 15)
    half = rs.group_advantages([1] * 8 + [0] * 8)
    assert round(one[0], 2) == 3.87 and round(one[-1], 2) == -0.26 and round(half[0], 2) == 1.0
    raw_one, raw_half = 2 * 16 * (1 / 16) * (15 / 16), 2 * 16 * 0.25
    norm_one, norm_half = float(np.abs(one).sum()), float(np.abs(half).sum())
    assert round(raw_one, 3) == 1.875 and raw_half == 8 and round(norm_one, 2) == 7.75 and round(norm_half) == 16
    assert round(raw_one / raw_half, 2) == 0.23 and round(norm_one / norm_half, 2) == 0.48


def test_q24():
    uniform, adaptive, out = rs.allocation()
    assert round(100 * uniform, 1) == 49.7 and round(100 * adaptive, 1) == 59.9 and round(100 * out) == 31


def test_q25():
    right, wrong = rs.majority_reward()
    assert round(100 * right, 1) == 40.8 and round(100 * wrong, 1) == 59.2


def test_q26():
    g = 3200 / 70
    assert round(g, 1) == 45.7 and round(64 - g, 1) == 18.3 and round(50 * 64 / g) == 70 == round(20 * 64 / (64 - g))


def test_q27():
    ps = np.random.default_rng(0).beta(0.6, 1.4, 500)
    assert round(float(ps.mean()), 3) == 0.277
    assert round(rs.eval_se(ps, 1), 3) == 0.020 and round(rs.eval_se(ps, 16), 3) == 0.012
    assert round(math.sqrt(ps.var() / 500), 3) == 0.011
    assert round(math.sqrt(2 * np.mean(ps * (1 - ps)) / 16 / 500), 3) == 0.006


def test_q28():
    assert round(100 * (0.92 - 0.18) / 0.82) == 90 and round(100 * 0.18 / 0.92) == 20


def test_q29():
    tokens = 512 * 16 * 4000
    assert round(tokens / 1e7, 1) == 3.3 and round(2 * 3e10 * tokens / 1e18) == 2 and round(6 * 3e10 * tokens / 1e18, 1) == 5.9
    assert 1e5 * 8 * 4000 == 3.2e9 and round(2 * 3e10 * 3.2e9 / 1e20, 1) == 1.9


def test_q30():
    assert round(0.12 * 0.85, 2) == 0.10 and round(0.02 * 0.40, 3) == 0.008 and 6000 / 800 == 7.5
