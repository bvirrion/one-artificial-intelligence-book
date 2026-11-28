"""Every number printed in the worked answers of Book 21, chapter 18."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_design_applied as d  # noqa: E402

NONNUMERIC = {}


def test_q1():
    r = d.company_index()
    assert r["chunks"] == 15e6 and round(r["fp16_gb"]) == 31 and round(r["int8_gb"]) == 15
    assert round(r["hours"], 1) == 3.1 and r["daily_changed_chunks"] == 150_000
    assert 15e6 * 500 == 7.5e9 and round(2 * 3e8 * 7.5e9 / 1e18, 1) == 4.5
    assert round(d.none_visible() * 100, 1) == 7.7
    s = d.r1_search_load()
    assert round(s["qps"]) == 52 and s["rerank_ms"] == 45 and round(s["rerank_gpus"], 1) == 2.3
    assert round(2 * 3e8 * 50 * 600 / 1e13, 1) == 1.8 and round(s["checks_per_s"], -1) == 520


def test_q2():
    r = d.support_kb()
    assert round(r["per_conversation"] * 100, 2) == 1.65 and round(r["model_month"]) == 660
    assert r["saved_month"] == 72_000
    assert round(d.two_proportion_n(), -2) == 2800 and 0.1 * 40_000 > d.two_proportion_n()
    assert round(d.sample_for_rate()) == 456


def test_q3():
    r = d.code_index()
    assert r["tokens"] == 2e8 and round(r["vectors_gb"], 1) == 0.8 and round(r["reindex_min"]) == 5
    assert r["files_per_day"] == 2000 and round(r["se_recall"] * 100, 1) == 2.6
    assert round(2 * 3e8 * 2e8 / 1e17, 1) == 1.2
    import math  # noqa: PLC0415
    assert round(math.sqrt(2) * 2.6 * 1.96) == 7
    t = d.r3_trigram()
    assert t["text_gb"] == 0.8 and round(t["index_gb"], 1) == 2.4


def test_q4():
    r = d.ci_agent()
    assert r["attempts"] == 1800 and round(r["model"], 2) == 2.25 and round(r["attempt"], 2) == 2.38
    assert round(r["compute_per_accept"], 1) == 7.9 and round(r["review_per_accept"], 1) == 9.7
    assert round(r["total_per_accept"], 1) == 17.6 and round(r["value"]) == 33
    assert round(5 / 60 * 100, 2) == 8.33 and round(r["accepted_per_day"]) == 540
    assert round(d.misclassified_real() * 100, 1) == 0.8
    c = d.r4_ci()
    assert c["proposals"] == 630 and c["review_h"] == 52.5 and round(100 * c["breakeven"]) == 16
    assert c["rerun_day"] == 1125 and round(c["rerun_per_accept"]) == 2
    low = 0.35 * 0.30  # if 30 % of proposals were accepted
    assert round(2.375 / low + 100 / 12 * 0.35 / low, 1) == 50.4
    assert round(0.30 / 0.35, 2) == 0.86


def test_q5():
    r = d.research()
    assert r["pages"] == 160 and r["read_tokens"] == 1.28e6
    assert round(r["large"], 2) == 4.56 and round(r["small"], 2) == 0.38 and round(r["synth"], 2) == 0.38
    assert round(r["serial_min"]) == 19 and r["parallel_s"] == 70
    residual, per_report, any_wrong = d.claims_with_error()
    assert round(residual * 100, 1) == 0.8 and round(per_report, 1) == 0.5 and round(any_wrong * 100) == 38
    f = d.r5_fetch()
    assert f["fetches"] == 160_000 and round(f["per_s"]) == 2 and f["domain_wait_s"] == 20


def test_q6():
    r = d.approvals()
    assert round(r["reviewed"]) == 3000 and round(r["hours"]) == 50 and round(r["people"], 2) == 6.25
    assert round(r["canaries_week"]) == 210 and round(r["se_catch"] * 100, 1) == 2.1
    u = d.r6_refunds()
    assert u["auto"] == 17_000 and u["audit_day"] == 170 and 7 * 170 == 1190
    assert round(u["se_points"], 1) == 0.4 and round(u["holiday_h"]) == 150 and round(u["holiday_people"]) == 19


def test_q7():
    single, step, chain = d.chain()
    assert round(single * 100, 1) == 85.9 and round(step, 4) == 0.9933 and round(chain * 100, 1) == 96.7
    k = d.r7_claims()
    assert k["per_step"] == 0.0315 and round(100 * k["per_claim"], 1) == 15.9 and round(k["day"], -1) == 790
    assert k["review_h"] == 50 and round(k["people"]) == 6


def test_q8():
    r = d.extraction()
    assert round(r["pages_per_hour"]) == 3333 and r["peak"] == 10_000
    assert round(r["page_small"] * 100, 2) == 0.23 and round((r["page"] - r["page_small"]) * 100, 2) == 0.17
    assert round(r["page"] * 100, 2) == 0.40 and round(r["doc"] * 100, 1) == 4.8
    assert round(r["all_right"] * 100) == 55
    assert round(0.02 * 0.15 * 100, 1) == 0.3
    assert round(30 * 0.2) == 6 and round(r["review_h"], -2) == 3300 and round(r["fte"]) == 21
    p = d.r8_peak_review(review_h=r["review_h"], fte=r["fte"])
    assert round(p["avg_on_duty"], 1) == 4.6 and round(p["peak_on_duty"]) == 14
    assert round(p["peak_fte"]) == 63 and round(10_000 * 1700 / 1e6) == 17


def test_q9():
    arrivals, load, c, served = d.staffing()
    assert arrivals == 2100 and load == 280 and c == 288 and round(served * 100) == 81
    _, load2, c2, _ = d.staffing(handoff=0.5)
    assert load2 == 400 and c2 == 409
    q = d.r9_concurrency()
    assert q["load_slots"] == 350 and q["slots"] == 360 and q["agents"] == 180
    assert round(q["rostered"]) == 257 and round(q["single_rostered"]) == 411


def test_q10():
    r = d.clinical()
    assert r["tokens_in"] == 6e7 and round(r["prefill_s"]) == 2100 and round(r["prefill_s"] / 60) == 35
    assert round(r["record_kb"]) == 89 and round(r["audit_tb"]) == 1
    assert round(d.zero_found_bound(150) * 100) == 2 and round(d.zero_found_bound(300) * 100) == 1
    v = d.r10_clinician()
    assert v["review_h"] == 250 and v["saved_h"] == 500 and 3000 * 15 / 60 == 750


def test_q11():
    r = d.cost_limit()
    assert round(r["base"] * 100, 1) == 2.4 and r["base_month"] == 72_000 and round(r["over"], 1) == 3.6
    assert round(r["target"] * 100, 2) == 0.67
    assert round(r["cached"] * 100, 2) == 1.59 and round(r["small"] * 100, 2) == 0.20
    assert round(r["mixed"] * 100, 2) == 0.62 and round(r["mixed_month"]) == 18_510
    assert round(r["base"] / r["small"]) == 12 and round(3 * r["mixed_month"], -2) == 55_500
    h = d.r11_self_host()
    assert round(h["prefill_s"], 2) == 0.19 and round(h["decode_s"], 2) == 0.03 and round(h["per_call_s"], 2) == 0.23
    assert round(h["per_call_cents"], 3) == 0.013 and round(h["month_h"], -1) == 560 and round(h["month_cost"], -2) == 1100
    assert round(9e6 * 0.7 * r["small"]) == 12_600 and round(100 * (1 - r["cached"] / r["base"])) == 34


def test_q12():
    r = d.on_prem()
    assert round(r["kv_token"] / 1e3) == 328 and round(r["room16_gb"]) == 468 and round(r["fit16"], -1) == 350
    assert round(r["room4_gb"]) == 573 and round(r["fit4"], -1) == 430
    assert round(r["rate"], 1) == 2.1 and round(r["active"]) == 25 and round(r["step_ms"], 1) == 5.8
    assert round(r["need_500_gb"]) == 671 and 400 * 0.03 == 12 and 2 * 70e9 / 8 / 1e9 == 17.5
    b = d.r12_burst(rate=r["rate"])
    assert round(b["active"]) == 75
