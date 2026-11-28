"""Every number printed in the invented papers and the answers of Book 21, chapter 21, checked against the seeded
simulations that wrote the papers."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "python"))

import iv_papers as p  # noqa: E402

NONNUMERIC = {}


def test_papers_as_printed():
    b, m = p.a_reported()
    assert list(b) == [56.8, 59.0, 43.6, 66.6, 73.7, 55.2, 48.2, 61.8]
    assert list(m) == [59.6, 60.1, 41.7, 67.6, 70.4, 56.8, 48.9, 62.0]
    method, base, _ = p.paper_b()
    assert round(min(method), 3) == 2.300 and round(base, 3) == 2.465
    c = p.c_summary()
    assert c["n"] == 400 and round(c["m_all"] * 100, 1) == 55.0 and round(c["b_all"] * 100, 1) == 50.2
    d = p.d_summary()
    assert round(d["model"] * 100, 1) == 71.8
    e = p.e_summary()
    assert [round(x, 3) for x in e["obs"]["dense"]] == [3.791, 3.063, 2.599]
    assert [round(x, 3) for x in e["obs"]["sparse"]] == [3.490, 2.903, 2.531]
    assert [round(g, 2) for g in e["gains"]] == [0.30, 0.16, 0.07]
    base, savings = p.f_savings()
    assert base == 15_222 and [p.steps_to(2.9, "curriculum", s) for s in p.F_SHIFTS] == [14_573, 14_704, 14_464]
    assert [round(100 * s, 1) for s in savings] == [4.3, 3.4, 5.0] and round(100 * np.mean(savings), 1) == 4.2
    t = np.array([30_000.0])
    assert round(float(p.f_curve(t, "baseline")[0]), 3) == 2.800
    assert round(float(np.mean([p.f_curve(t, "curriculum", s)[0] for s in p.F_SHIFTS])), 3) == 2.798


def test_q1():
    assert round(p.binom_se(0.568, 500), 3) == 0.022 and round(math.sqrt(2) * p.binom_se(0.568, 500) * 100, 1) == 3.1
    steps, acc = p.a_curve(56.8, seed=1)
    assert steps[-1] == 10_000 and round(acc[-1], 1) == 56.8  # the chart ends at the table's value


def test_q2():
    assert round(p.e_summary()["per_decade"], 2) == 0.47 and 1e22 / 1e19 == 1000


def test_q3():
    method, base, _ = p.paper_b()
    assert round(method[0], 3) == 2.391 and round(base - method[0], 3) == 0.074 and round(base - min(method), 3) == 0.165


def test_q4():
    c = p.c_summary()
    by = dict((y, a) for y, a, _ in c["by_year"])
    assert by[2024] < by[2023] and by[2025] < by[2023]


def test_q5():
    assert round(1.5 * math.sqrt(2), 2) == 2.12 and round(p.a_gap_chance(), 3) == 0.139
    diff, se = p.a_replication()
    assert round(diff, 2) == 0.50 and round(se, 2) == 0.43


def test_q6():
    assert round(2 * (2.8 * 1.5) ** 2, 1) == 35.3 and p.a_seeds_needed() == 36
    assert round(1.5 * math.sqrt(2 / 5), 2) == 0.95


def test_q7():
    assert p.wins_by_chance() == 37 / 256 and round(p.wins_by_chance() * 100, 1) == 14.5
    b, m = p.a_reported()
    assert round(float((m - b).mean()), 2) == 0.28
    b_all, m_all, i, j = p.paper_a()
    d = m_all[j] - b_all[i]
    assert d[0] >= 2.4 and (d > 0).sum() == 6
    gains = sorted(round(float(x), 1) for x in (m - b) if x > 0)  # the printed table
    assert gains == [0.2, 0.7, 1.0, 1.1, 1.6, 2.8] and sum(g <= 1.1 for g in gains) == 4


def test_q8():
    method, base, sweep = p.paper_b()
    assert round(min(sweep), 3) == 2.326 and round(min(sweep) - min(method), 3) == 0.026
    assert round(p.b_loss(1e-4, 4e-4, 2.320), 3) == 2.465
    assert round((min(sweep) - min(method)) / (base - min(method)), 2) == 0.16
    def surviving(best):
        floor = 2.465 - 0.4 * math.log10(1e-4 / best) ** 2
        return min(p.b_loss(lr, best, floor) for lr in p.B_LRS) - min(method)
    assert round(surviving(3e-4), 3) == 0.074 and surviving(5e-4) < 0


def test_q9():
    r = p.b_answers()
    assert round(r["correct_m"]) == 595 and round(r["wrong_m"]) == 105
    assert round(r["correct_b"]) == 640 and round(r["wrong_b"]) == 160
    assert round((r["correct_b"] - r["correct_m"]) / (r["wrong_b"] - r["wrong_m"]), 2) == 0.82


def test_q10():
    c = p.c_summary()
    year, seen, m, b = p.paper_c()
    before = year < 2024
    assert before.sum() == 260 and round(m[before].mean() * 100, 1) == 63.1 and round(b[before].mean() * 100, 1) == 48.1
    assert c["n_after"] == 140 and round(c["m_after"] * 100, 1) == 40.0 and round(c["b_after"] * 100, 1) == 54.3
    assert c["seen"] == 150 and c["n_clean"] == 250
    assert round(c["m_clean"] * 100, 1) == 41.6 and round(c["b_clean"] * 100, 1) == 48.8
    assert round((c["m_clean"] - c["b_clean"]) * 100, 1) == -7.2
    assert round(p.paired_se(m[~seen], b[~seen]) * 100, 1) == 4.5
    assert round(p.paired_se(m[year >= 2024], b[year >= 2024]) * 100, 1) == 6.1
    import csv  # noqa: PLC0415
    rows = list(csv.DictReader(open(ROOT / "figdata/interviews-2/21-paper-discussion/c_years.csv")))
    above = [int(r["year"]) for r in rows if float(r["method"]) > float(r["baseline"])]
    assert above == [2019, 2021, 2022, 2023]  # all but 2020 before 2024, none from 2024


def test_q11():
    d = p.d_summary()
    assert round(d["length"] * 100, 1) == 68.1 and (d["model"] - d["length"]) * 100 < 4
    assert d["near_n"] == 462 and round(d["near_length"] * 100, 1) == 50.9 and round(d["near_model"] * 100, 1) == 59.7


def test_q12():
    e = p.e_summary()
    assert e["cross"] == 1e20 and round(e["true_gain"], 3) == -0.060 and round(e["pred_gain"], 3) == 0.007
    a, b = e["gain_fit"]
    assert round(a * 1e20 ** (-b), 3) == 0.033 and round(1000 * 1e20**-0.2 - 0.1, 6) == 0


def test_q13():
    assert round(p.run_hours()) == 83 and round(8 * p.run_hours()) == 667 and 6 * 1e9 * 2e10 == 1.2e20


def test_q14():
    base32 = p.steps_to(3.2, "baseline")
    s32 = np.mean([1 - p.steps_to(3.2, "curriculum", s) / base32 for s in p.F_SHIFTS])
    base28 = p.steps_to(2.8, "baseline")
    s28 = np.mean([1 - p.steps_to(2.8, "curriculum", s) / base28 for s in p.F_SHIFTS])
    assert base32 == 3664 and round(s32 * 100) == 10 and base28 == 29_932 and round(s28 * 100, 1) == 1.2
    assert round(np.mean([p.steps_to(2.9, "curriculum", s) for s in p.F_SHIFTS])) == 14_580


def test_q15():
    assert p.run_hours(3e9, 6e10) == 750 and round(4 * 750 + 8 * p.run_hours()) == 3667
    assert round(5000 - 4 * 750 - 8 * p.run_hours()) == 1333


def test_q16():
    mean, sd, lo, hi = p.t_interval([100 * s for s in p.f_savings()[1]])
    assert round(mean, 1) == 4.2 and round(sd, 2) == 0.79 and round(lo, 1) == 2.3 and round(hi, 1) == 6.2
    se2 = 0.79 * math.sqrt(2 / 3)
    assert round(se2, 2) == 0.65 and round(4.303 * se2, 1) == 2.8 and round(2.776 * se2, 1) == 1.8


def test_q17():
    assert 30 + 45 + 75 + 60 + 45 + 45 == 300


def test_q18():
    assert round(0.0125 * 50, 2) == 0.62 and round(0.042 * 50, 1) == 2.1
    assert round(4 * 750 + 8 * p.run_hours(), -2) == 3700


def test_q19():
    sd = p.t_interval([100 * s for s in p.f_savings()[1]])[1]
    assert round(p.detectable(sd, 2), 1) == 2.2
    assert round(2 * (2.8 * 0.79) ** 2, 1) == 9.8 and 20 * 750 == 15_000
    _, end = p.f_savings(2.80)
    assert round(float(np.std([100 * s for s in end], ddof=1)), 2) == 0.24


def test_q20():
    assert round(2 * p.run_hours(), -1) == 170
