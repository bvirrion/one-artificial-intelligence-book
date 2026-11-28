"""Every number printed in the answers to Book 21, chapter 10 (Interpretability and Alignment): selectivity and
probes on seeded synthetic activations (controls, confounds, capacity, difference of means against a whitened
direction), interference under superposition and the toy model, a TopK autoencoder on planted features, patching
arithmetic, and the scoring of monitors and control protocols."""

import math
import sys
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_interp as ip  # noqa: E402

NONNUMERIC = {29: "planning an interpretability investigation: cites the other answers' methods, no new number"}


def test_q1():
    assert 92 - 85 == 7


def test_q2():
    assert round(math.sqrt(10 / 512), 2) == 0.14 and round(math.sqrt(100 / 512), 2) == 0.44


def test_q3():
    assert 16 * 4096 == 65_536 and round(2 * 4096 * 65_536 / 1e8, 1) == 5.4 and round(1e9 * 4096 * 2 / 1e12, 1) == 8.2


def test_q4():
    assert round(100 * (2.9 - 0.4) / (3.4 - 0.4)) == 83


def test_q5():
    assert 0.01 * 1e6 + 0.9 * 10 == 10_009 and round(100 * 9 / 10_009, 2) == 0.09 and round(100 * 491 / 1e6, 2) == 0.05


def test_q6():
    assert round(0.1**3, 3) == 0.001


def test_q7():
    assert round(math.exp(-1), 2) == 0.37 and round(math.log(20) * 1e7 / 1e7, 1) == 3.0


def test_q8():
    s = ip.selectivity_study()
    assert [round(100 * a, 1) for a in s["linear"]] == [87.7, 75.6] and [round(100 * a, 1) for a in s["mlp"]] == [88.8, 98.7]
    assert round(100 * (s["linear"][0] - s["linear"][1])) == 12 and round(100 * (s["mlp"][0] - s["mlp"][1])) == -10


def test_q9():
    train, test, cp, cc = ip.confound_probe()
    assert round(100 * train, 1) == 88.5 and round(100 * test, 1) == 56.0 and round(cp, 2) == 0.67 and round(cc, 2) == 0.69
    assert round((cc * 2.0) / (cp * 0.5)) == 4  # the confound's planted signal is 2.0, the property's 0.5


def test_q10():
    assert 90 - (5 + 5) == 80


def test_q11():
    assert round(100 * (6.0 - 2.40) / (6.0 - 2.10)) == 92 and round(2.40 - 2.10, 2) == 0.30


def test_q12():
    train, test = ip.capacity_probe()
    assert train == 1.0 and round(100 * test, 1) == 50.3


def test_q13():
    patches = 24 * 50
    full, approx = patches * 50 * 2 * 7e9, 4 * 50 * 2 * 7e9
    assert patches == 1200 and round(full / 1e14, 1) == 8.4 and round(approx / 1e12, 1) == 2.8 and full / approx == 300


def test_q14():
    assert (85 - 10) / 5 == 15


def test_q15():
    old, new = ip.wilson(21, 300), ip.wilson(9, 300)
    assert [round(100 * x, 1) for x in old] == [4.6, 10.5] and [round(100 * x, 1) for x in new] == [1.6, 5.6]
    se = math.sqrt(0.07 * 0.93 / 300 + 0.03 * 0.97 / 300)
    assert round(100 * (1 - 9 / 21)) == 57 and round(100 * se, 1) == 1.8 and round(0.04 / se, 2) == 2.26
    assert round(2 * stats.norm.sf(0.04 / se), 2) == 0.02
    lse = math.sqrt(1 / 9 - 1 / 300 + 1 / 21 - 1 / 300)
    rr = 9 / 21
    assert round(100 * (1 - rr * math.exp(1.96 * lse))) == 8 and round(100 * (1 - rr * math.exp(-1.96 * lse))) == 80


def test_q16():
    caught, deferred = ip.trusted_monitoring(2.0, defer=0.04)
    assert round(stats.norm.isf(0.01), 2) == 2.33 and round(stats.norm.isf(0.05), 2) == 1.64
    assert round(100 * caught, 1) == 37.2 and round(100 * deferred, 1) == 26.7
    assert round(100 * stats.norm.sf(stats.norm.isf(0.05) - 2), 1) == 63.9


def test_q17():
    assert round(100 * ip.trusted_monitoring(2.5)[0], 1) == 56.9 and round(100 * ip.trusted_monitoring(1.2)[0], 1) == 13.0


def test_q18():
    caught = ip.trusted_monitoring(2.0)[0]
    assert round(stats.norm.cdf(2 / math.sqrt(2)), 2) == 0.92
    assert round(100 * 0.001 * caught / (0.001 * caught + 0.999 * 0.01), 1) == 3.6


def test_q19():
    assert 12 / 400 == 0.03 and 3 / 400 == 0.0075 and round(stats.fisher_exact([[12, 388], [3, 397]])[1], 3) == 0.034


def test_q20():
    s = ip.sae_study()
    assert round(100 * s[32][0]) == 22 and round(100 * s[32][2]) == 66 and s[32][3] == 0
    assert s[64][0] == 1.0 and round(100 * s[64][2], 1) == 87.5 and s[64][3] == 0
    assert s[128][0] == 1.0 and round(100 * s[128][2], 1) == 87.6 and round(100 * s[128][3]) == 23
    assert round(ip.active_count(), 2) == 0.25


def test_q21():
    got = [ip.toy_superposition(sparsity=s)[0] for s in (0.0, 0.7, 0.9, 0.99)]
    assert got == [5, 10, 12, 18]
    assert ip.toy_superposition(sparsity=0.7)[1] > 0.99


def test_q22():
    q, win = ip.upfront_auditing()
    assert round(q, 4) == 0.0004 and round(100 * win, 1) == 90.5 and round((1 - q) ** 200, 2) == 0.92
    a = 0.02
    assert round(1 - (1 - a) * a ** (a / (1 - a)), 3) == 0.095 and round(1 - win, 3) == 0.095
    assert round((1 - (1 - a) * a ** (a / (1 - a))) / a, 1) == 4.8  # upfront; random audits give exactly a


def test_q23():
    caught, deferred = ip.trusted_monitoring(2.0, defer=0.04)
    run = 1 - caught - deferred
    assert round(100 * run, 1) == 36.1 and round(100 * caught / (caught + run)) == 51
    assert round(0.04 * (0.9 - 0.6) * 100, 1) == 1.2


def test_q24():
    z = stats.norm.isf(0.05 / 2400)
    assert 0.05 * 1200 == 60 and round(z, 1) == 4.1 and round(0.1 / math.sqrt(50), 3) == 0.014
    assert round(z * 0.1 / math.sqrt(50), 3) == 0.058


def test_q25():
    assert round(100 * (0.05 - 0.02) / 0.68, 1) == 4.4 and round(100 * 0.005 / 0.68, 1) == 0.7
    assert round(100 * 0.005 / 0.18, 1) == 2.8


def test_q26():
    dm, lda, cos = ip.diff_means_vs_whitened()
    assert round(100 * dm) == 69 and round(100 * lda) == 94 and round(cos, 2) == 0.72


def test_q27():
    summed, any_step = ip.trajectory_catch()
    assert round(0.8 * math.sqrt(5), 2) == 1.79 and round(100 * summed, 1) == 29.5 and round(100 * any_step, 1) == 9.1
    assert round(stats.norm.isf(1 - 0.99**0.2), 2) == 2.88


def test_q28():
    assert 100 - 70 == 30


def test_q30():
    caught, deferred = ip.trusted_monitoring(2.0, audit=0.005, defer=0.045)
    run = 1 - caught - deferred
    assert round(stats.norm.isf(0.005), 2) == 2.58 and round(caught, 3) == 0.282 and round(deferred, 3) == 0.356
    assert round(run, 3) == 0.361 and round(100 * caught / (caught + run)) == 44
    assert round(2 * math.sqrt(5), 1) == 4.5 and round(100 * ip.trusted_monitoring(2 * math.sqrt(5), audit=0.005)[0]) == 97
    z = stats.norm.isf(0.005)
    assert round(100 * stats.norm.sf(z - 2 / math.sqrt(5)), 1) == 4.6 and round(2 / math.sqrt(5), 2) == 0.89
    z_max = stats.norm.isf(1 - (1 - 0.005) ** (1 / 5))
    assert round(z_max, 2) == 3.09 and round(100 * stats.norm.sf(z_max - 2), 1) == 13.8
