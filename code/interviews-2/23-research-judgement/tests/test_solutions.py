"""Every number printed in the answers of Book 21, chapter 23."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "python"))

import iv_judgement as j  # noqa: E402

NONNUMERIC = {3: "which crossed run separates a data change from a code change"}


def test_q1():
    r = j.change_per_hour()
    assert r["A"] == 0.15 and r["B"] == 0.03 and round(r["C"], 4) == 0.0045 and round(r["A"] / r["B"]) == 5
    assert round(r["A"] / r["C"]) == 33


def test_q2():
    fewer, more = j.tokenizer()
    assert round(fewer, 2) == 0.20 and round(more, 2) == 0.25


def test_q4():
    assert round(j.z_at(2.0), 1) == 2.9 and round(j.z_at(0.5), 2) == 0.71


def test_q5():
    value, net = j.evi()
    assert round(value) == 24_000 and round(net) == 4000


def test_q6():
    pos, neg = j.posterior()
    assert round(pos, 2) == 0.75 and round(neg, 3) == 0.125


def test_q7():
    assert round(j.bernoulli_entropy(), 3) == 0.325


def test_q8():
    assert round(0.3 * math.sqrt(2), 2) == 0.42 and round(j.agree_chance() * 1e4, 1) == 1.9
    assert round((100 / 2000) / (0.42 * math.sqrt(2 * math.pi)) * 100) == 5
    assert round((100 / 500) / (0.42 * math.sqrt(2 * math.pi)) * 100) == 19


def test_q9():
    m, s, lo, hi = j.t_summary([1.1, 0.8, 1.3, 0.9, -2.0], 2.776)
    assert round(m, 2) == 0.42 and round(lo, 2) == -1.28 and round(hi, 2) == 2.12
    m, s, lo, hi = j.t_summary([1.1, 0.8, 1.3, 0.9], 3.182)
    assert round(m, 2) == 1.03 and round(lo, 2) == 0.67 and round(hi, 2) == 1.38


def test_q10():
    m, b = j.mixture()
    assert round(m * 100) == 58 and round(b * 100) == 77


def test_q11():
    assert round(j.sign_test(), 2) == 0.55 and 330 + 165 + 55 + 11 + 1 == 562 and round(562 / 2048, 3) == 0.274
    assert round((2.8 / 0.015) ** 2 * 11 / 200, -2) == 1900


def test_q12():
    assert round(2.0 - 1.8, 1) == 0.2


def test_q13():
    assert j.tokens_per_param(1e9, 2e10) == 20 and round(j.tokens_per_param(3e9, 2e10), 1) == 6.7 and 20 * 3e9 == 6e10


def test_q14():
    keep, switch = j.continue_or_switch()
    assert keep == 2.0 and round(switch, 1) == 1.2


def test_q15():
    assert round(j.killed_exact(), 4) == 0.3141 and round(j.killed_by_streak(), 4) == 0.3148
    assert round(0.4**3, 3) == 0.064


def test_q16():
    ranked = j.rank_projects()
    assert ranked[0][1] == "tokenizer" and round(ranked[0][0], 1) == 1.4
    assert sorted(round(r[0], 1) for r in ranked[1:]) == [1.0, 1.0]
    assert round(0.2 * 20 / 5, 1) == 0.8


def test_q17():
    kept, stop = j.shrinking()
    assert [g for _, g in kept] == [2.0, 1.0, 0.5] and stop == (1e22, 0.25)


def test_q18():
    r, rest, total = j.tuning_cap()
    assert round(r, 3) == 0.333 and round(rest, 2) == 0.05 and round(total, 2) == 1.25


def test_q19():
    assert round(j.chance_above(), 3) == 0.115 and j.chance_above(se=0.25) < 0.01


def test_q20():
    rho, top, top3, proxy, full = j.proxy_ranking()
    assert round(rho, 2) == 0.57 and round(top * 100) == 39 and round(top3 * 100) == 73
    order_p = list(np.argsort(-proxy) + 1)
    order_f = list(np.argsort(-full) + 1)
    assert order_p[1] == 6 and order_f.index(6) >= 7
    assert proxy[2] < np.median(proxy) and order_f.index(3) <= 2
    import csv  # noqa: PLC0415

    from scipy import stats
    rows = list(csv.DictReader(open(ROOT / "figdata/interviews-2/23-research-judgement/proxy.csv")))
    chart = stats.spearmanr([float(r["proxy"]) for r in rows], [float(r["full"]) for r in rows])[0]
    assert round(chart, 1) == 0.3


def test_q21():
    assert j.lr_transfer() == 3.75e-4


def test_q22():
    spent, left = j.ladder()
    assert spent == 6500 and left == 3500


def test_q23():
    saved, net = j.rehearsal()
    assert round(saved) == 1000 and round(net) == 500


def test_q24():
    assert round(j.recipe_value(0.9, 1.0, 0.02), 2) == 0.30 and round(j.recipe_value(0.4, 3.0, 0.10), 2) == -1.80
    assert round(0.4 * 3, 1) == 1.2 and round(0.9 * 1, 1) == 0.9


def test_q25():
    (ev, chosen, cost), (gev, greedy, gcost) = j.best_subset()
    assert round(ev, 1) == 5.8 and cost == 1000 and set(chosen) == {"data filter", "tokenizer", "longer context",
                                                                     "distillation"}
    assert round(gev, 1) == 5.6 and gcost == 900 and greedy[:2] == ("data filter", "tokenizer")
