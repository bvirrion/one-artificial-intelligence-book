"""Every number printed in the answers to Book 21, chapter 11 (Safeguards and Security): cascades and layered
defences at base rates, ban thresholds, the membership bound of differential privacy, injection exposure, extraction
throughput, drift, streaming filters, poisoning audits, canary exposure, DP accounting with lab.dp, Laplace counts,
trigger search, and the seeded evasion, membership and poisoning studies."""

import math
import sys
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_safe as sf  # noqa: E402

NONNUMERIC = {}


def test_q1():
    recall, fpr, cost = sf.cascade()
    assert round(recall, 3) == 0.882 and round(100 * fpr, 2) == 0.02 and cost == 2.0


def test_q2():
    assert round(0.2**3, 3) == 0.008


def test_q3():
    flag, win = 0.98 * 0.9, 0.02
    lose = flag / (flag + win)
    assert round(flag, 3) == 0.882 and round(lose, 3) == 0.978
    assert round(100 * (1 - lose**3), 1) == 6.5 and round(100 * (1 - lose**10)) == 20
    assert round(100 * (1 - (lose**3) ** 10)) == 49


def test_q4():
    assert [round(100 * math.exp(e) * 0.01, 2) for e in (0.1, 1)] == [1.11, 2.72] and round(math.exp(8) * 0.01, 1) == 29.8


def test_q5():
    assert round(100 * (1 - 0.995**30)) == 14
    per_task = 1 - (1 - 0.005 * 0.05) ** 30
    assert round(100 * per_task, 2) == 0.75 and round(10_000 * per_task) == 75


def test_q6():
    assert 1e9 / (10 * 100) == 1e6 and round(1e6 / 86_400, 1) == 11.6 and 1e9 / (10 * 1e6) == 100


def test_q7():
    assert round(stats.norm.isf(0.01), 2) == 2.33 and round(100 * stats.norm.sf(stats.norm.isf(0.01) - 0.5), 1) == 3.4


def test_q8():
    assert 32 - 1 == 31 and round(32 / 40, 1) == 0.8


def test_q9():
    assert round(100 * 0.14 * 0.30, 1) == 4.2 and round(100 * 0.14 * 0.30 * 0.1, 2) == 0.42


def test_q10():
    assert round(100 * (1 - 0.998**500)) == 63 and round(math.log(0.05) / math.log(0.998), 1) == 1496.4
    assert math.ceil(math.log(0.05) / math.log(0.998)) == 1497


def test_q11():
    assert round(math.log2(1e9), 1) == 29.9 and round(math.log2(1e9) - math.log2(1000), 1) == 19.9
    assert round(math.log2(math.e), 1) == 1.4


def test_q12():
    rows = [(0.01, 1.0, 10_000), (0.01, 0.8, 10_000), (0.01, 1.0, 20_000), (0.01, 1.5, 10_000), (0.005, 1.0, 20_000)]
    assert [round(sf.epsilon(*r)[0], 1) for r in rows] == [7.5, 11.9, 11.0, 3.9, 5.0]
    assert 0.01 * 10_000 == 0.005 * 20_000 == 100  # the equal-epoch pair is 7.5 against 5.0


def test_q13():
    sd, half, sd_lab = sf.laplace_counts()
    assert round(2 * math.sqrt(2), 2) == 2.83 and round(sd, 1) == 2.8 and round(2 * math.log(20), 1) == 6.0
    assert round(half, 1) == 6.0 and abs(sd_lab - 2.83) < 0.1 and 30 * 0.5 == 15


def test_q14():
    n = 50_000**3
    assert n == 1.25e14 and round(n / 1e6 / 365.25 / 1e3) == 342


def test_q15():
    assert round(0.3 * 0.2, 2) == 0.06 and round((1 - 0.85) / 0.06, 1) == 2.5


def test_q16():
    assert round(1 / 256, 4) == 0.0039 and round(math.sqrt(1e6) / 256, 1) == 3.9 and round(1000 / 4096, 2) == 0.24
    from scipy.optimize import brentq
    target = sf.epsilon(0.01, 1.0, 10_000)[0]
    sigma = brentq(lambda s: sf.epsilon(0.16, s, 625)[0] - target, 0.5, 10, xtol=1e-4)
    assert round(sigma, 1) == 3.1 and round(16 / sigma) == 5


def test_q17():
    caught, out = sf.evasion()
    assert round(100 * caught) == 97 and [round(100 * out[q]) for q in (1, 10, 100)] == [46, 63, 68]


def test_q18():
    auc, tpr, auc_v, tpr_v = sf.membership()
    assert round(auc, 3) == 0.611 and round(100 * tpr, 2) == 0.36 and round(auc_v, 3) == 0.615
    assert round(100 * tpr_v, 2) == 1.25 and round(tpr_v / tpr, 1) == 3.5 and round(tpr_v / 0.001) == 13


def test_q19():
    assert round(sf.epsilon(0.01, 1.0, 10_000)[0], 1) == 7.5 and round(sf.epsilon(0.01, 1.5, 10_000)[0], 1) == 3.9
    assert 100 / 0.01 == 10_000


def test_q20():
    p = stats.norm.sf(5)
    assert round(p * 1e7, 1) == 2.9 and round(p * 1e9) == 287 and round(math.log2(1e9) - math.log2(p * 1e9), 1) == 21.7


def test_q21():
    per = 1 - 0.999 ** (1 / 16)
    assert round(100 * (1 - 0.999**16), 1) == 1.6 and round(per * 1e5, 1) == 6.3
    assert round(stats.norm.isf(0.001), 2) == 3.09 and round(stats.norm.isf(per), 2) == 3.84
    assert round(100 * stats.norm.sf(stats.norm.isf(0.001) - 4)) == 82 and round(100 * stats.norm.sf(stats.norm.isf(per) - 4)) == 57


def test_q22():
    out = sf.poisoning()
    assert all(0.9620 <= out[p][0] <= 0.9645 for p in out)
    assert [round(100 * out[p][1], 1) for p in (0, 5)] == [3.5, 4.1] and [round(100 * out[p][1]) for p in (20, 50, 200)] == [44, 68, 90]


def test_q23():
    rows = [sf.wilson(k, 400) for k in (12, 4, 0)]
    assert [round(100 * x, 1) for x in rows[0]] == [1.7, 5.2] and [round(100 * x, 1) for x in rows[1]] == [0.4, 2.5]
    assert rows[2][0] == 0 and round(100 * rows[2][1], 1) == 1.0
    assert round(stats.fisher_exact([[4, 396], [0, 400]])[1], 2) == 0.12 and 3 / 400 == 0.0075


def test_q24():
    injected = 50_000 * 0.02 * 0.01
    assert round(injected) == 10 and round(injected * 0.05, 1) == 0.5


def test_q25():
    assert 1000 / 100_000 == 0.01 and round(sf.epsilon(0.01, 1.5, 10_000)[0], 1) == 3.9
    assert round(sf.epsilon(0.01, 1.5, 10_000, delta=1e-6)[0], 1) == 4.3
