"""Every number printed in the answers to Book 21, chapter 4 (Pretraining Data): the funnel and mixture arithmetic,
hash collisions, MinHash estimates and banding, shingles under edits, chains of near-duplicates, a quality filter
with a planted bias, and n-gram contamination tests under edits."""

import math
import sys
from pathlib import Path

from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_corpus as co  # noqa: E402

NONNUMERIC = {17: "reasoning about redaction; the only number is given in the stem"}


def test_q1():
    tokens = 2e9 * 4000 / 4
    assert tokens == 2e12 and 2e9 * 60e3 == 1.2e14 and 2e9 * 4e3 == 8e12
    assert tokens * 0.5 * 0.3 == 3e11 and round(0.5 * 0.3, 2) == 0.15 and 0.5**4 == 1 / 16


def test_q2():
    assert round(1.4e12 / (4 * 5e12), 2) == 0.07 and round(0.07 * 5e12) == 3.5e11
    assert round(1.4e12 / 5e11, 1) == 2.8


def test_q3():
    keys = 1e10 * (16 + 8)
    assert keys == 2.4e11 and round(keys / 256 / 1e6) == 938 and round(1e10 / 256 / 1e7, 1) == 3.9
    assert co.expected_collisions(1e10, 128) < 1e-18 and co.expected_collisions(1e10, 64) > 1


def test_q4():
    j = 80 / 120
    se = math.sqrt(j * (1 - j) / 128)
    assert round(j, 3) == 0.667 and round(se, 3) == 0.042
    est = co.minhash_estimates(80, 20, 128, 2000)
    assert round(est.mean(), 3) == 0.666 and round(est.std(), 3) == 0.042
    assert round(0.7 - j, 3) == 0.033 and round((0.7 - j) / se, 1) == 0.8 and round(1 - norm.cdf(0.8), 2) == 0.21


def test_q5():
    run = 1e12
    passes = [0.7 * run / 5e12, 0.15 * run / 3e11, 0.1 * run / 5e10, 0.05 * run / 1e10]
    assert [round(x, 2) for x in passes] == [0.14, 0.5, 2.0, 5.0]


def test_q6():
    grams = 200_000 * (60 - 13 + 1)
    assert grams == 9_600_000 and round(grams * 8 / 1e6) == 77 and 1e12 * 8 == 8e12
    assert round(grams * 1e12 / 2**64, 2) == 0.52


def test_q7():
    real = 1e9 / 1000
    found = 0.9 * real
    false = 0.005 * (1e9 - real)
    assert found == 9e5 and round(false / 1e6, 1) == 5.0 and round((found + false) / 1e6, 1) == 5.9
    assert round(found / (found + false), 3) == 0.153 and real - found == 1e5
    assert round(100 * (found + false) / 1e9, 1) == 0.6


def test_q8():
    lost = 0.45 * 1e11
    assert lost == 4.5e10 and round(100 * lost / 1.8e12, 1) == 2.5


def test_q9():
    t, a, b = co.two_group_threshold(0.2, 0.5)
    assert round(t, 3) == 0.618 and round(a, 3) == 0.268 and round(b, 3) == 0.132
    assert round(b / (a + b), 2) == 0.33


def test_q10():
    flops = 2 * 1e8 * 1e3 * 1e10
    assert flops == 2e21 and round(flops / 1.6e14 / 3600) == 3472
    train = 6 * 7e9 * 2e12
    assert train == 8.4e22 and round(100 * flops / train, 1) == 2.4


def test_q11():
    p = {(b, r): [co.candidate_probability(j, b, r) for j in (0.8, 0.3)] for b, r in ((20, 5), (10, 10))}
    assert round(p[(20, 5)][0], 4) == 0.9996 and round(p[(20, 5)][1], 3) == 0.047
    assert round(p[(10, 10)][0], 3) == 0.679 and round(p[(10, 10)][1] * 1e5, 1) == 5.9
    assert round(1e12 * p[(20, 5)][1] / 1e10, 1) == 4.7 and round(1e12 * p[(10, 10)][1] / 1e7, 1) == 5.9
    assert round(0.3**5, 4) == 0.0024
    assert round((1 / 20) ** (1 / 5), 2) == 0.55 and round((1 / 10) ** (1 / 10), 2) == 0.79


def test_q12():
    assert [round((0.95) ** k, 3) for k in (3, 5, 13)] == [0.857, 0.774, 0.513]
    assert [round(co.edit_jaccard_formula(0.05, k), 3) for k in (3, 5, 13)] == [0.750, 0.631, 0.345]
    assert [round(co.edit_jaccard(0.05, k), 3) for k in (3, 5, 13)] == [0.751, 0.632, 0.345]
    s = 2 * 0.8 / 1.8
    assert round(s, 3) == 0.889 and round(100 * (1 - s ** (1 / 5)), 1) == 2.3


def test_q13():
    unique = 0.3e13 / 10 + 0.7e13
    assert unique == 7.3e12 and round(1e13 / unique, 2) == 1.37
    assert round(100 * 3e11 / unique, 1) == 4.1  # clustered content, share of the unique tokens


def test_q14():
    sizes = [1e12, 1e11, 1e10, 1e9]
    w1 = co.temperature_weights(sizes, 1.0)
    w3 = co.temperature_weights(sizes, 0.3)
    assert [round(x, 4) for x in w1] == [0.9001, 0.0900, 0.0090, 0.0009]
    assert [round(x, 3) for x in w3] == [0.532, 0.267, 0.134, 0.067]
    assert [round(1e12 * w / n, 2) for w, n in zip(w3, sizes, strict=True)] == [0.53, 2.67, 13.37, 67.03]
    assert [round(n**0.3) for n in sizes] == [3981, 1995, 1000, 501]
    assert round(1e12 * w1[3] / 1e9, 1) == 0.9


def test_q15():
    assert round(3000 / 3800, 3) == 0.789
    x = 160 / 2560
    assert x == 0.0625 and round(3000 * x / (3000 * x + 800 * (1 - x)), 3) == 0.2


def test_q16():
    assert 20 - 13 + 1 == 8


def test_q18():
    out = co.biased_filter()
    assert round(out["global_good_a"], 3) == 0.963 and round(out["global_good_b"], 3) == 0.733
    assert round(out["b_share_kept"], 3) == 0.305
    assert round(out["per_good_a"], 3) == 0.893 and round(out["per_good_b"], 3) == 0.900
    assert round(out["mean_q_kept_per"], 3) == 0.995 and round(out["mean_q_kept_global"], 3) == 0.939


def test_q19():
    s = 0.98**5
    assert round(s, 3) == 0.904 and round(s / (2 - s), 3) == 0.825
    s100 = 0.98**100
    assert round(s100, 2) == 0.13 and round(s100 / (2 - s100), 2) == 0.07
    m = co.chain_mean(20, 0.02)
    assert round(m[1], 3) == 0.827 and round(m[20], 3) == 0.070
    assert round(co.candidate_probability(0.825, 20, 5), 5) == 0.99993


def test_q20():
    assert 3e12 / 5e11 == 6 and 3e12 / 1.5e12 == 2


def test_q21():
    got = {(n, p): co.clean_window_probability(50, n, p) for n in (8, 13) for p in (0.05, 0.1, 0.2)}
    assert round(100 * got[(13, 0.05)], 1) == 98.6 and round(100 * got[(13, 0.1)], 1) == 87.2
    assert round(100 * got[(13, 0.2)], 1) == 41.6
    assert round(100 * got[(8, 0.05)], 1) == 100.0 and round(100 * got[(8, 0.1)], 1) == 99.7
    assert round(100 * got[(8, 0.2)], 1) == 90.2
    assert round(0.9**13, 2) == 0.25 and round(0.9**8, 2) == 0.43 and 50 - 13 + 1 == 38 and 50 - 8 + 1 == 43


def test_q22():
    assert 40_000 > 0 and round(20 / 500, 2) == 0.04


def test_q23():
    assert 0.5 < 0.65


def test_q24():
    before, during = 0.05 * 9e11, 0.3 * 1e11
    assert before == 4.5e10 and during == 3e10 and (before + during) / 1e10 == 7.5


def test_q25():
    raw = 2e10 * 1000
    web = raw * 0.7 * 0.5 * 0.3
    assert raw == 2e13 and round(web / 1e12, 1) == 2.1
    run = 2e12
    passes = [0.7 * run / web, 0.2 * run / 3e11, 0.08 * run / 5e10, 0.02 * run / 1e10]
    assert [round(x, 2) for x in passes] == [0.67, 1.33, 3.2, 4.0]
    assert 2 * 1e8 * 1e3 * 7e9 == 1.4e21
    assert 2 * 1e8 * 1e3 * 3.5e9 == 7e20  # after a first stage keeping half
