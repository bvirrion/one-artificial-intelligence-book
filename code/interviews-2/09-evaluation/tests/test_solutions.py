"""Every number printed in the answers to Book 21, chapter 9 (Evaluation): ceilings and floors, grader correction
and its audit interval, position bias, pass^k over mixtures and from few trials, n-gram survival, template spread,
evaluation cost, design effects, judge tilt, multiple comparisons with lab.evalstats, clustered benchmarks and agent
suites simulated with seeds, stratified production samples, abstention scoring, Elo gaps, judge ties, release gates and the
length an agent can handle."""

import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_evals as ev  # noqa: E402
from lab import evalstats  # noqa: E402

NONNUMERIC = {
    34: "designing a release evaluation: the budget split quotes the other answers' numbers, no new number",
}


def logit(p):
    return math.log(p / (1 - p))


def test_q1():
    assert round(100 * math.sqrt(0.95 * 0.05 / 500), 2) == 0.97 and round(96 - 95.4, 1) == 0.6


def test_q2():
    assert round(100 * ev.corrected_rate(0.70, 0.95, 0.85), 2) == 68.75 and round(0.95 + 0.85 - 1, 2) == 0.8


def test_q3():
    assert round((0.7 + 0.5) / 2, 2) == 0.6 and round((0.7 - 0.5) / 2, 2) == 0.1


def test_q4():
    assert round(0.8**8, 3) == 0.168
    assert round(0.95**8, 3) == 0.663 and round(0.65**8, 3) == 0.032 and round((0.95**8 + 0.65**8) / 2, 3) == 0.348


def test_q5():
    s, n = ev.ngram_survival(0.1)
    s3, n3 = ev.ngram_survival(1 / 3)
    assert round(s, 3) == 0.254 and round(n) == 48 and round(s3, 4) == 0.0051 and round(n3) == 1


def test_q6():
    x = np.array([71, 74, 69, 76, 72.0])
    assert round(x.mean(), 1) == 72.4 and round(x.std(ddof=1), 1) == 2.7 and round(x.std(ddof=1) / math.sqrt(5), 1) == 1.2
    assert round(float(((x - x.mean()) ** 2).sum()), 1) == 29.2 and round(100 * math.sqrt(0.72 * 0.28 / 1000), 1) == 1.4


def test_q7():
    tokens = 35 * 5000 * 1500
    once = tokens * 2 * 7e10
    train = 6 * 7e10 * 2e12
    assert round(tokens / 1e8, 1) == 2.6 and round(once / 1e19, 1) == 3.7 and round(100 * 100 * once / train, 1) == 0.4
    assert round(train / 1e23, 1) == 8.4


def test_q8():
    assert round((0.70 - 0.25) / 0.75, 2) == 0.6


def test_q9():
    assert round(100 * 450 / 700, 1) == 64.3 and (450 + 300 / 2) / 1000 == 0.6


def test_q10():
    rows = [(m, round(ev.design_effect(m, 0.3), 1), round(n / ev.design_effect(m, 0.3))) for m, n in
            ((10, 1000), (5, 1000), (20, 1000), (15, 1500))]
    assert rows == [(10, 3.7, 270), (5, 2.2, 455), (20, 6.7, 149), (15, 5.2, 288)]


def test_q11():
    assert round(logit(0.56), 3) == 0.241 and round(logit(0.6), 3) == 0.405
    assert round(100 / (1 + math.exp(-(logit(0.6) - logit(0.56)))), 1) == 54.1


def test_q12():
    assert round(5 * (1 - 2 * 0.1), 1) == 4 and round(1 / 0.8**2, 2) == 1.56


def test_q13():
    assert (82 - 71) - (75 - 73) == 9


def test_q14():
    assert round(0.12 * 97 + 0.88 * 80, 1) == 82.0


def test_q15():
    d = np.array([2, 1, -1, 3, -0.5])
    se = d.std(ddof=1) / math.sqrt(5)
    t = stats.t.ppf(0.975, 4)
    assert round(d.mean(), 1) == 0.9 and round(d.std(ddof=1), 2) == 1.67 and round(se, 2) == 0.75
    assert round(t, 2) == 2.78 and round(d.mean() - t * se, 1) == -1.2 and round(d.mean() + t * se, 1) == 3.0


def test_q16():
    ps = [0.001, 0.008, 0.012, 0.03, 0.04, 0.2, 0.5, 0.7]
    assert evalstats.holm(ps) == [True] + [False] * 7 and evalstats.bh(ps) == [True] * 3 + [False] * 5
    assert round(0.05 / 8, 3) == 0.006 and round(0.05 / 7, 3) == 0.007
    assert [round(0.05 * i / 8, 3) for i in (1, 2, 3)] == [0.006, 0.013, 0.019]


def test_q17():
    mean, naive, clustered = ev.agent_trials()
    assert round(100 * mean, 1) == 51.3 and round(100 * naive, 1) == 4.1 and round(100 * clustered, 1) == 5.7


def test_q18():
    assert round(100 * 0.62 / 0.97, 1) == 63.9


def test_q19():
    r = 0.99**0.1
    assert round(r, 3) == 0.999 and round(math.log(0.05) / math.log(r)) == 2981


def test_q20():
    in_flag, out_flag = 0.8 * 0.002 / 0.02, 0.2 * 0.002 / 0.98
    assert 500 * 0.002 == 1 and round(250 * in_flag) == 20 and round(250 * out_flag, 1) == 0.1
    assert round(100 * in_flag) == 8 and round(100 * out_flag, 3) == 0.041


def test_q21():
    assert round(100 * 20 / 600, 1) == 3.3


def test_q22():
    assert round(0.8 * 0.8, 2) == 0.64 and round(0.64 - 0.16, 2) == 0.48
    assert round(0.64 + 0.2 * 0.3, 2) == 0.70 and round(0.70 - 0.30, 2) == 0.40


def test_q23():
    def win(d):
        return 1 / (1 + 10 ** (-d / 400))

    assert round(100 * win(100), 1) == 64.0 and round(100 * win(30), 1) == 54.3
    assert round((1.96 * 0.5 / (win(30) - 0.5)) ** 2) == 518
    assert round(win(30) - 0.5, 4) == 0.0431
    assert round(((1.96 + 0.84) * 0.5 / (win(30) - 0.5)) ** 2, -1) == 1060


def test_q24():
    naive, clustered = ev.clustered_benchmark()
    assert round(100 * naive.interval.estimate, 1) == 4.6
    assert round(100 * naive.interval.se, 1) == 2.1 and round(naive.p, 3) == 0.025
    assert round(100 * clustered.interval.se, 1) == 2.8 and round(clustered.p, 2) == 0.10


def test_q25():
    corrected, naive = ev.corrected_interval()
    assert [round(100 * x, 1) for x in corrected] == [63.6, 74.2] and [round(100 * x, 1) for x in naive] == [68.0, 72.0]
    assert round(100 * (corrected[1] - corrected[0]), 1) == 10.6 and round(100 * math.sqrt(0.85 * 0.15 / 100), 1) == 3.6
    m, s, c = 0.70, 0.95, 0.85
    assert round(-(m + c - 1) / (s + c - 1) ** 2, 2) == -0.86 and round((s - m) / (s + c - 1) ** 2, 2) == 0.39
    assert round(100 * math.sqrt(0.95 * 0.05 / 100), 1) == 2.2
    widths = {k: ev.corrected_interval(**{k: v}) for k, v in (("audit_pass", 200), ("audit_fail", 200), ("items", 4000))}
    assert [round(100 * (w[0][1] - w[0][0]), 1) for w in widths.values()] == [9.1, 9.8, 10.1]


def test_q26():
    z, mean = ev.membership_z()
    assert round(mean, 1) == 20.8 and round(z, 1) == 9.0 and round(math.sqrt(500 / 24 * 23 / 24), 2) == 4.47


def test_q27():
    p, se = ev.order_probability()
    q, se2 = ev.order_probability(discordant=0.04)
    assert round(100 * se, 1) == 1.0 and round(100 * p) == 69 and round(100 * se2, 2) == 0.63 and round(100 * q) == 79


def test_q28():
    true, plug_mean, plug = ev.pass_hat_k_plugin()
    assert round(true, 3) == 0.286 and round(plug_mean, 3) == 0.132 and round(plug, 3) == 0.440


def test_q29():
    z, se = ev.two_proportions(0.021, 0.023, 50_000)
    z2, se2 = ev.two_proportions(0.021, 0.023, 50_000, deff=1 + 4 * 0.2)
    assert round(100 * se, 3) == 0.093 and round(z, 2) == 2.16 and round(2 * stats.norm.sf(z), 2) == 0.03
    assert round(100 * se2, 3) == 0.124 and round(z2, 2) == 1.61 and round(2 * stats.norm.sf(z2), 2) == 0.11


def test_q30():
    v = ev.judge_calls()
    assert [round(v[j], 2) for j in (1, 2, 3, 4)] == [2.6, 2.4, 2.53, 2.75] and min(v, key=v.get) == 2
    assert round(math.sqrt(1 / 0.3), 1) == 1.8


def test_q31():
    assert round(0.3 * 60 + 0.7 * 45, 1) == 49.5 and round(0.7 * 60 + 0.3 * 45, 1) == 55.5


def test_q32():
    alarm = stats.norm.sf(2)
    assert round(100 * alarm, 1) == 2.3 and round(100 * (1 - (1 - alarm) ** 52)) == 70
    assert round(100 * stats.norm.sf(1)) == 16
    assert round(100 * stats.norm.sf(2 / math.sqrt(2)), 1) == 7.9


def test_q33():
    step, half = ev.horizon([(10, 0.82), (20, 0.67), (40, 0.45)])
    assert round(step, 3) == 0.980 and round(half) == 35 and round(100 * step**100, 1) == 13.6
    assert [round(p ** (1 / s), 3) for s, p in ((10, 0.82), (20, 0.67), (40, 0.45))] == [0.980] * 3
    assert round(math.log(step), 4) == -0.0200


def test_q35():
    assert round(100 * ev.agent_trials()[2]) == 6
