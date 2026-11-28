"""Every computed number in the answers of Book 21, chapter 22. The other answers give a structure for the reader's
own facts, with illustrative figures only."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_project as p  # noqa: E402

NONNUMERIC = {
    1: "how to divide five minutes and open; the figures in the template are illustrative",
    2: "describing a team's division of work",
    3: "explaining a problem to two audiences; illustrative figures",
    4: "what must accompany a reported number",
    5: "which diagram to draw",
    6: "how to defend a metric",
    11: "copied baselines: what can differ",
    13: "telling a failed approach",
    14: "ten times and a tenth of the compute",
    15: "building against reusing a library",
    16: "where four months went",
    22: "what to add to a textbook project",
    23: "separating one's additions from a tutorial; illustrative figures",
}


def test_q7():
    assert p.majority() == 0.9


def test_q8():
    assert round(p.sd_from_range(71.2, 73.0, 5), 2) == 0.77
    assert round(p.sd_from_range(71.2, 73.0, 5) / math.sqrt(5), 2) == 0.35
    assert round(p.d2_check(), 2) == 2.33
    assert round(p.sd_from_range(71.2, 73.0, 5) / math.sqrt(5) * math.sqrt(2) * 2, 1) == 1.0


def test_q9():
    assert round(p.mde_unpaired() * 100, 1) == 9.1 and round(p.mde_paired() * 100, 1) == 5.1


def test_q10():
    optimism, se = p.best_of()
    assert round(optimism * 100, 1) == 3.3 and round(se * 100, 1) == 1.8
    assert round(p.expected_max_normal(), 2) == 1.87


def test_q12():
    c = p.serving_cost()
    assert round(c["small"]) == 73_000 and round(c["large"]) == 511_000 and round(c["large"] - c["small"]) == 438_000


def test_q17():
    se, z = p.paired_z()
    assert round(se * 100, 2) == 0.95 and round(z, 2) == 1.27 and round(p.needed_items(), -2) == 4900
    assert round(0.09 * 1000) == 90


def test_q18():
    final, sweep, total, dollars = p.repeat_cost()
    assert final == 384 and sweep == 1152 and final + sweep == 1536
    assert round(total) == 1766 and round(dollars) == 3533 and round(total, -1) == 1770


def test_q19():
    naive, steady, medians, lo, hi = p.timings()
    assert round(naive, 2) == 1.40 and round(steady, 2) == 1.81 and round(medians, 2) == 1.78
    assert round(lo, 2) == 1.75 and round(hi, 2) == 1.87


def test_q20():
    assert round(p.deattenuate(0.62) * 100, 1) == 67.1 and round(p.deattenuate(0.66) * 100, 1) == 72.9
    assert round((p.deattenuate(0.66) - p.deattenuate(0.62)) * 100, 1) == 5.7
    assert round(2 * 0.85 - 1, 2) == 0.7 and round(1 / 0.7, 2) == 1.43
    a, b = p.judged_sim()
    assert round(a * 100, 1) == 62.0 and round(b * 100, 1) == 66.0


def test_q21():
    tps4, c4 = p.cost_per_million(batch=4)
    tps256, c256 = p.cost_per_million(batch=256)
    assert round(tps4, -1) == 860 and round(c4 * 100) == 65
    assert round(tps256, -2) == 35_700 and round(c256 * 100, 1) == 1.6 and round(c4 / c256) == 42
    assert round(2 * 7e9 / 3e12 * 1e3, 1) == 4.7 and round(2 * 7e9 / 3e12 * 0.5e15 / 1.4e10) == 167
    assert round(2 * 7e9 * 256 / 0.5e15 * 1e3, 1) == 7.2
    t4, k4, _ = p.cost_per_million_kv(batch=4)
    t256, k256, s256 = p.cost_per_million_kv(batch=256)
    assert p.KV_7B == 131_072 and round(256 * 1000 * p.KV_7B / 2**30, 1) == 31.2 and round(256 * 1000 * p.KV_7B / 1e9, 1) == 33.6 and round(s256 * 1e3, 1) == 15.9
    assert round(t256, -2) == 16_100 and round(k256 * 100, 1) == 3.4 and round(k4 / k256) == 20
    _, k4s, _ = p.cost_per_million_kv(batch=4, context=500)
    _, k256s, s256s = p.cost_per_million_kv(batch=256, context=500)
    assert round(s256s * 1e3, 1) == 10.3 and round(k4s / k256s) == 30


def test_q24():
    runs, main, abl, spare = p.month_plan()
    assert runs == 96 and main == 20 and abl == 15 and spare == 61


def test_q25():
    r = p.defence()
    assert round(r["gain"] * 100) == 7 and round(r["se"] * 100, 1) == 1.7
    assert round(r["lo"] * 100, 1) == 3.7 and round(r["hi"] * 100, 1) == 10.3 and round(r["se_people"] * 100, 1) == 2.3
