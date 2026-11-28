"""Every number printed in the worked answers of Book 21, chapter 19."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_design_classic as d  # noqa: E402

NONNUMERIC = {}


def test_q1():
    r = d.feed()
    assert round(r["qps"], -3) == 23_000 and round(r["peak_qps"], -3) == 46_000
    assert round(r["scores"] / 1e6, 1) == 11.6 and round(r["accel"], 1) == 3.9 and round(r["peak_accel"], 1) == 7.7
    assert r["impressions"] == 2e10 and r["per_new"] == 1000 and round(r["se_ctr"] * 100, 2) == 0.44
    assert r["impressions"] == 50e6 * 40 * 10 and round(100 * r["se_ctr"], 2) == 0.44
    f = d.r1_features(qps=r["qps"])
    assert f["request_mb"] == 1 and round(f["gb_per_s"]) == 23 and round(f["peak_gb_per_s"]) == 46
    assert f["item_table_gb"] == 20


def test_q2():
    assert round(d.booking(0.12, 0.2, 0.3) * 100, 2) == 0.72 and round(d.booking(0.08, 0.2, 0.9) * 100, 2) == 1.44
    deff, n = d.design_effect()
    assert round(deff) == 51 and round(n, -2) == 19_600
    a = d.r2_acceptance()
    assert a["requests_day"] == 1.2e6 and round(a["per_host_month"]) == 36 and round(a["se_points"]) == 8
    assert round(2e6 * 30 * 0.10) == 6e6


def test_q3():
    early, left = d.news()
    assert round(early * 100) == 21 and left == 0.25
    s = d.r3_news()
    assert round(s["scores_per_s"], -4) == 580_000 and round(s["cores"]) == 5 and round(s["per_arm"], -3) == 235_000


def test_q4():
    r = d.product_search()
    assert r["per_query_ms"] == 8 and r["cores"] == 40 and r["per_query_ms"] / 4 == 2
    assert d.r4_index() == 12.8


def test_q5():
    full, small = d.legal()
    assert full == 13_200 and small == 4_200
    assert d.judging() == (4000, 200)
    lat = d.r5_latency()
    assert round(lat["rerank_s"], 2) == 0.05 and lat["summary_s"] == 12.0 and 2 * 1e8 * 100 * 1000 == 2e13
    assert 200 * 20 == 4000 and 200 * 40 == 8000 and 200 * 30 == 6000 and 8000 * 3 / 60 == 400


def test_q6():
    tail, cost = d.query_parse()
    assert tail == 4e7 and round(cost) == 3500 and round(d.price(200, 30, 0.25, 1.25) * 1e6, 1) == 87.5
    t = d.r6_tagger()
    assert round(t["qps"], -1) == 1160 and round(t["tail_qps"], -1) == 460 and round(t["cores"], 1) == 2.3


def test_q7():
    r = d.click_data()
    assert r["raw_tb"] == 2 and round(r["kept"] / 1e6) == 595 and round(r["kept_tb"], 2) == 0.12
    assert round(d.recalibrate(0.2) * 100, 1) == 1.2
    assert round(d.late_clicks() * 100, 1) == 91.8 and round((1 - d.late_clicks()) * 100) == 8
    j = d.r7_join()
    assert round(j["rate"], -3) == 116_000 and round(j["buffer_gb_5"]) == 7 and round(j["buffer_gb_30"]) == 42


def test_q8():
    r = d.auction()
    assert r["ecpm_a"] == 40 and r["ecpm_b"] == 50 and round(r["cpc_b"], 2) == 0.80
    assert round(r["true_ecpm_b"], 1) == 38.5 and round(r["rev_b_true"], 1) == 30.8
    assert round(r["rev_a"] - r["rev_b_true"], 1) == 7.7 and round((r["rev_a"] - r["rev_b_true"]) / r["rev_a"] * 100) == 20
    c = d.r8_calibration()
    assert round(c[2000], 1) == 2.2 and round(c[20]) == 22


def test_q9():
    w = d.profile()
    assert round(w.min(), 1) == 0.4 and round(w.max(), 1) == 1.6
    assert d.pacing()[1] == 4.5 and d.pacing(full_rate=1000)[1] == 14.25
    traffic, uniform, prof = d.evening()
    assert round(traffic * 100) == 44 and round(uniform * 100) == 34 and round(prof * 100) == 43
    spends = [d.pacing(policy="profile", seed=s)[0] for s in range(100)]
    assert round(sum(spends) / 100) == 9988 and round(min(spends)) == 9941
    assert round(min(w), 1) == 0.4 and int(w.argmin()) in (7, 8) and round(max(w), 1) == 1.6 and w[0] > 1
    over, share = d.r9_lag()
    assert round(over, -1) == 330 and round(100 * share, 1) == 3.3 and round(1e6 / 900, -2) == 1100


def test_q10():
    r = d.cascade()
    assert r["bad"] == 1e6 and r["flagged"] == 2e7 and r["tp1"] == 950_000
    assert round(r["precision1"] * 100, 2) == 4.75 and round(r["llm_cost"]) == 2500
    assert round(r["tp2"]) == 855_000 and round(r["fp2"]) == 190_500
    assert round(r["precision"] * 100) == 82 and round(r["recall"] * 100) == 86
    assert r["missed"] == 50_000 and round(1 / r["miss_rate"], -3) == 20_000 and round(r["labels_for_100"] / 1e6) == 2
    h = d.r10_humans()
    assert round(h["second_out"] / 1e6, 2) == 1.05 and round(h["middle"], -3) == 314_000
    assert round(h["hours"], -2) == 2600 and round(h["people"], -1) == 330


def test_q11():
    hours, eight, six = d.reviewers()
    assert round(hours) == 1667 and round(eight) == 208 and round(six) == 278
    fifo, pri, ratio, longest = d.review_queue()
    assert round(fifo / 1e6, 1) == 1.0 and round(pri / 1e6, 2) == 0.23 and round(ratio, 1) == 4.3 and longest == 8
    assert round(d.headcount(on_duty=six)) == 389
    b = d.r11_backlog()
    assert round(b["per_hour"], -2) == 8300 and round(b["excess"], -3) == 67_000 and round(b["clear_h"]) == 40


def test_q12():
    r = d.appeals()
    assert r["appeals"] == 30_000 and r["overturned"] == 6000 and r["hours"] == 1000
    assert round(r["se_audit"] * 100, 2) == 0.67 and round(r["audit_hours"]) == 67
    p = d.r12_appeals()
    assert p["appeals"] == 60_000 and p["hours"] == 2000
    assert round(p["se_points"], 1) == 0.7 and round(p["ci_points"], 1) == 1.3
