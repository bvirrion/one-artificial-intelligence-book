"""Every number printed in the worked answers of Book 21, chapter 20."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_design_multimodal as d  # noqa: E402

NONNUMERIC = {}


def test_q1():
    r = d.transcription()
    assert round(r["audio_per_hour"]) == 1389 and r["stretch"] == 1.2
    assert round(r["busy"], 1) == 16.7 and round(r["peak"]) == 50 and round(r["cost"]) == 24_000
    assert round(r["per_audio_hour"] * 100, 1) == 2.4 and round(r["storage_tb"], 1) == 14.4
    assert round(3 * 0.01 * 1.2 * 60, 1) == 2.2
    w = d.r1_diarise()
    assert w["windows"] == 432 and w["diarise_s"] == 54


def test_q2():
    r = d.car_paths()
    assert r["weights_gb"] == 1.5 and r["device_token"] == 25 and r["device_tps"] == 40
    assert r["device_prefill"] == 1000 and round(r["device"] / 1e3, 1) == 1.5
    assert r["cloud"] == 720 and round(r["cloud_bad"] / 1e3, 1) == 1.6
    c = d.r2_cached_prefill()
    assert c["prefill_ms"] == 60 and round(c["device_ms"] / 1e3, 1) == 0.6 and c["device_ms"] < r["cloud"]
    assert d.wake_hours() == 1000


def test_q3():
    load, lines, blocked = d.phone()
    assert load == 15 and lines == 24 and round(blocked * 100, 2) == 0.84
    assert d.erlang_b(23, 15) > 0.01
    assert round(d.success_se() * 100, 1) == 1.6
    assert d.r3_turn() == 800
    s = d.r3_staff()
    assert s["load"] == 4 and s["staff"] == 7 and s["p_wait"] < 0.2 and d.erlang_c(6, 4) > 0.2
    assert round(s["day_h"]) == 27


def test_q4():
    r = d.text_to_image()
    assert r["tflops"] == 240 and r["seconds"] == 0.6 and round(r["accel_h"]) == 833
    assert round(r["busy"]) == 35 and round(r["peak"]) == 69 and round(r["cents"], 3) == 0.033
    assert round(r["month"]) == 50_000 and r["speedup"] == 15 and round(8 * r["seconds"], 1) == 4.8
    q = d.r4_queue()
    assert round(q["peak_rate"]) == 116 and round(q["per_accel"], 1) == 1.7 and round(q["at_capacity"]) == 69
    assert round(q["fleet"]) == 87 and round(4 * r["seconds"], 1) == 2.4


def test_q5():
    r = d.visual_index()
    assert round(r["fp16_gb"]) == 51 and r["pq_gb"] == 3.2
    assert round(r["new_accel_s"]) == 22 and round(r["full_accel_h"], 1) == 0.6
    assert round(d.recall_se() * 100, 1) == 1.3
    q = d.r5_search()
    assert round(q["qps"]) == 69 and q["scan_ms"] == 320 and q["probe_ms"] == 3.2 and round(q["encoder_accel"], 3) == 0.003
    assert 0.01 * 3.2e9 / 1e6 == 32


def test_q6():
    r = d.invoices()
    assert round(r["page_cents"], 2) == 0.27 and round(r["month"]) == 8100 and round(r["all_lines"] * 100) == 85
    q = d.r6_queue()
    assert q["queued"] == 450_000 and q["hours"] == 7500 and round(q["people"]) == 47


def test_q7():
    r = d.video_index()
    assert r["frames"] == 3.6e9 and round(r["full_h"]) == 44 and round(r["full_cost"]) == 88
    assert round(r["frames"] * 17.5e9 / 1e19, 1) == 6.3
    assert round(r["emb_tb"], 1) == 3.7 and round(r["shot_emb_tb"], 1) == 1.1
    assert r["asr_h"] == 2000 and r["shots"] == 9e8 and round(r["caption_h"], -2) == 9300
    assert round(r["daily_h"]) == 20
    x = d.r7_index()
    assert x["vectors"] == 1.08e9 and round(x["pq_gb"]) == 69 and round(x["shard_gb"]) == 17
    assert round(x["vectors"] * 1024 / 1e12, 1) == 1.1


def test_q8():
    assert d.clip_tokens() == (30, 3600, 108_000) and d.clip_tokens(seconds=10)[2] == 216_000
    r = d.clip_service()
    lin, att, step = d.dit_step()
    assert round(lin / 1e15, 2) == 0.43 and round(att / 1e15, 2) == 2.87 and round(step / 1e15, 1) == 3.3
    assert round(att / step, 2) == 0.87 and round(100 * step / 1e15) == 330
    assert round(r["accel_s"]) == 825 and round(r["group_s"]) == 103 and round(r["accel_h"], -2) == 45_800
    assert round(r["busy"], -2) == 1900 and round(r["per_clip"] * 100) == 46 and r["speedup"] == 12.5
    f = d.clip_service(steps=8, guidance=1)
    assert round(8 * step / 1e15) == 26 and round(f["accel_s"]) == 66 and f["per_clip"] < 0.04
    assert round(f["group_s"], 1) == 8.2 and round(f["busy"], -1) == 150
    v = d.r8_variants()
    assert round(v["ten_ratio"], 1) == 3.7 and round(v["preview_pf"], 2) == 0.29 and round(v["preview_ratio"], 1) == 11.5
    assert v["preview_s"] < 1
    q = d.r8_queue()
    assert round(q["rate"], 1) == 2.3 and round(q["groups_avg"]) == 239 and round(q["groups_peak"]) == 477
    assert round(q["accel_peak"], -2) == 3800 and round(q["backlog"], -3) == 33_000 and round(q["backlog"] / q["rate"] / 3600) == 4
