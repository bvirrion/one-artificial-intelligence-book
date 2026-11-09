"""Every number in chapter 1's solutions, recomputed."""
import math

import numpy as np
import pytest
from scipy.stats import beta, norm


def quantile(values, probs, q):
    """Smallest v with at least q of the mass at or below v."""
    order = np.argsort(values)
    v, c = np.asarray(values)[order], np.cumsum(np.asarray(probs)[order])
    return v[np.searchsorted(c, q - 1e-12)]


def test_exercise_1():
    stamps = [0.30, 0.34, 0.39, 0.43, 0.60]
    gaps = np.diff(stamps)
    assert gaps == pytest.approx([0.04, 0.05, 0.04, 0.17]) and gaps.mean() == pytest.approx(0.075)
    assert round(5 / 0.6, 2) == 8.33


def test_exercise_2():
    e2e = 0.8 + 199 * 0.04
    assert e2e == pytest.approx(8.76) and round(200 / e2e, 1) == 22.8 and round(1200 / e2e) == 137


def test_exercise_3():
    assert 8192 // 4 == 2048 and 2048 * 0.005 == pytest.approx(10.24)


def test_exercise_4():
    a = ([10, 100], [0.996, 0.004])
    b = ([20, 1000], [0.985, 0.015])
    pooled = ([10, 100, 20, 1000], [0.498, 0.002, 0.4925, 0.0075])
    assert quantile(*a, 0.99) == 10 and quantile(*b, 0.99) == 1000 and quantile(*pooled, 0.99) == 20
    assert quantile(*a, 0.995) == 10 and quantile(*b, 0.995) == 1000 and quantile(*pooled, 0.995) == 1000
    assert (0.498 + 0.4925, 0.498 + 0.4925 + 0.002) == pytest.approx((0.9905, 0.9925))


def test_exercise_5():
    total = sum(1.5 + 0.035 * c for c in range(16, 116))
    assert total == pytest.approx(379.25) and round(100 * 150 / total) == 40


def test_exercise_6():
    assert [round(0.99**n, 3) for n in (50, 200)] == [0.605, 0.134] and f"{0.99**1000:.1e}" == "4.3e-05"


def test_exercise_7():
    z = norm.ppf(0.995)
    assert round(z, 4) == 2.5758
    assert round(z * z * 0.99 * 0.01 / 0.0005**2) == 262_742
    assert round(z * z * 0.9 * 0.1 / 0.005**2) == 23_886


def test_exercise_8():
    assert round(1 - 0.99**20, 3) == 0.182 and round(0.99 ** (1 / 20), 6) == 0.999498
    assert round(1 - 0.99**100, 2) == 0.63 and round(0.99**0.01, 5) == 0.99990


def test_problem():
    per_word = 101 / 50
    assert per_word == pytest.approx(2.02)
    assert round(1000 / (6 * per_word), 1) == 82.5
    assert round(1000 / (6 * 1.3)) == 128
    assert int((500 - 1.5) / 0.035) == 14_242 and round(498.5 / 35, 1) == 14.2
    assert int((82.5 - 1.5) / 0.035) == 2314 and round(81 / 35, 1) == 2.3
    assert 1.5 + 35 * 101 == 3536.5
    assert round(0.99**100, 3) == 0.366 and math.ceil(math.log(0.05) / math.log(0.99)) == 299
    se = math.sqrt(0.003 * 0.997 / 1000)
    assert round(se, 4) == 0.0017 and round(0.003 + 1.96 * se, 4) == 0.0064
    assert round(beta.ppf(0.975, 4, 997), 4) == 0.0087
    assert round(1 - 0.999**199, 3) == 0.181


def test_tokens_per_word_of_the_sentence():
    from lab.chat import load_tokenizer
    text = "The old house stood at the end of the lane. " * 5
    assert len(load_tokenizer().encode(text)) == 101 and len(text.split()) == 50
