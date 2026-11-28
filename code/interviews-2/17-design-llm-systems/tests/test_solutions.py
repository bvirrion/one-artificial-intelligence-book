"""Every number printed in the worked answers of Book 21, chapter 17."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "python"))

import iv_design_llm as d  # noqa: E402

NONNUMERIC = {}


def test_q1():
    r = d.finetune_service()
    assert r["flops"] == 9.6e17
    assert round(r["hours"], 2) == 0.67
    assert round(r["busy"]) == 14 and round(r["peak"]) == 42
    assert round(r["adapter_params"] / 1e6, 1) == 8.4 and round(r["adapter_mb"]) == 17
    assert round(r["store_10k_gb"]) == 168
    assert round(5000 * r["hours"], -2) == 3300 and round(5000 * r["hours"] / r["peak"]) == 80
    assert 17e6 / 25e9 < 1e-3  # loading an adapter takes under a millisecond
    assert 2 * 8e9 / 1e9 == 16 and 1e4 * 16 / 1e3 == 160
    a = d.r1_adapters()
    assert a["weights_gb"] == 16 and round(a["extra_gb"], 1) == 1.1 and round(100 * a["extra_share"], 1) == 6.7
    assert round(a["step_ms"], 1) == 5.7 and round(2 * 8e9 / 3e12 * 1e3, 1) == 5.3 and round(100 * a["flops_share"], 1) == 0.1


def test_q2():
    r = d.batch_api()
    assert round(r["idle_h"]) == 7200 and r["batch"] == 262
    assert round(r["prefill_h"]) == 76
    k = d.batch_api_kv()  # the decode step reads the cache as well as the weights
    assert k["batch"] == 262 and round(k["chat_ms"], 1) == 14.7 and round(k["step_ms"], 1) == 25.3
    assert round(64 * 2000 * 160e3 / 2 / 1e9) == 10 and round(262 * 2000 * 160e3 / 2 / 1e9) == 42
    assert round(k["chat_tps"], -1) == 4340 and round(k["batch_tps"], -1) == 10_350 and round(k["ratio"], 1) == 2.4
    assert round(k["decode_h"]) == 11 and round((r["prefill_h"] + k["decode_h"]) / r["idle_h"] * 100) == 1
    assert round(1 / k["ratio"], 2) == 0.42  # a batch decode token costs about 40 % of an interactive one
    assert round(k["job_prefill_h"], -1) == 1890 and round(k["job_decode_h"], -1) == 270
    assert (k["job_prefill_h"] + k["job_decode_h"]) / r["idle_h"] < 1 / 3
    # rounds 4 and 5
    assert round(r["prefill_h"] + k["decode_h"]) == 86 and round(r["idle_h"] / 86, -1) == 80
    assert round(k["evict_s"]) == 36
    e = d.r2_evictions(evict_s=k["evict_s"])
    assert round(e["lost_gpu_h"], -1) == 200 and round(100 * e["share"], 1) == 2.7


def test_q3():
    r = d.tracker()
    assert r["points"] == 10**11 and r["raw_tb"] == 1.6 and r["stored_gb"] == 320
    assert r["writes_per_s"] == 40_000 and r["plot_points"] == 10**7 and r["plot_mb_downsampled"] == 16
    rr = d.r3_reads()
    assert rr["query_mb"] == 48 and rr["mb_per_s"] == 80 and rr["live_share"] == 0.04
    assert round(rr["buffer_mb_per_h"], 1) == 1.2
    assert 64 * 8 == 512


def test_q4():
    r = d.data_pipeline()
    assert r["html_tb"] == 500 and r["text_tb"] == 50
    assert r["tokens_raw"] == 12.5e12 and round(r["tokens_kept"] / 1e12, 1) == 3.5
    assert round(r["kept_tb_uint32"]) == 14
    assert round(r["cpu_h"], -3) == 56_000 and round(r["days_on_cores"], 1) == 2.3
    assert round(r["clf_h"], -1) == 430
    assert round(d.minhash_detect(0.8), 3) == 0.947 and round(d.minhash_detect(0.9), 4) == 0.9999
    assert round(d.minhash_detect(0.5), 3) == 0.061 and round(d.minhash_detect(0.7), 2) == 0.61
    e = d.r4_dedup()
    assert e["docs"] == 4e9 and round(e["signatures_tb"]) == 2 and round(e["shuffle_tb"]) == 1
    assert round(e["bloom_mb"], -1) == 120 and e["sample_pages"] == 1e8 and round(e["sample_cpu_h"], -1) == 560
    assert round(e["sample_clf_h"]) == 4


def test_q5():
    r = d.long_run()
    assert round(r["job_mtbf_h"], 1) == 7.3 and round(r["stops"]) == 295
    assert r["ckpt_tb"] == 1.4 and round(r["d2h_ms"]) == 7 and round(r["write_s"]) == 70
    assert round(r["tau_min"]) == 12
    assert round(r["first"] * 100, 1) == 5.0 and round(r["exact"] * 100, 1) == 5.1
    assert round(r["lost_days"], 1) == 4.4
    assert round(r["rollback_share"] * 100, 2) == 0.09
    assert round(24 / r["job_mtbf_h"]) == 3
    s = d.r5_restart(mtbf_h=r["job_mtbf_h"], interval_min=r["tau_min"])
    assert round(100 * s["restart_share"], 1) == 2.3 and round(s["saved_days_half"]) == 1 and round(s["stops_per_day"], 1) == 3.3
    assert round(s["nodes_out"]) == 7 and round(100 * s["storage_busy"]) == 10 and s["storage_tb"] == 133


def test_q6():
    load, out = d.pool()
    assert load == 120
    pw, wait, util, acc = out[125]
    assert round(pw * 100) == 55 and round(wait) == 20 and round(util * 100) == 96
    pw, wait, util, acc = out[130]
    assert round(pw * 100) == 27 and round(wait) == 5
    pw, wait, util, acc = out[140]
    assert round(pw * 100, 1) == 4.8 and wait < 0.5 and round(util * 100) == 86 and acc == 1120
    assert round(1120 / 6) == 187 and round(140 / 6) == 23 and 140 - 23 == 117
    load2, w = d.r6_month_end()
    assert load2 == 144 and w[140] == 1.0
    assert [round(100 * w[c]) for c in (150, 155, 160)] == [51, 27, 13]


def test_q7():
    base, survive, factor = d.regions()
    assert base == 1500 and survive == 2250 and factor == 1.5
    assert d.regions(n=4)[1] == 2000 and round(d.regions(n=4)[2], 2) == 1.33
    assert d.regions(per_gpu=1000)[0] == 3000 and d.regions(per_gpu=1000)[1] == 4500
    g = d.r7_regions()
    assert g["wan_s"] == 112 and g["fanout_min"] == 17.5 and g["spare_gpu_h"] == 18_000
    assert g["eu_pair"] == 1000 and round(g["canary_requests"], -2) == 7700


def test_q8():
    r = d.routing()
    assert round(r["to_large"], 2) == 0.48 and round(r["cost"], 2) == 0.39
    assert round(r["saving"] * 100) == 45 and round(r["cascade"], 2) == 0.44 and round(r["worse"], 2) == 0.04
    sweep = d.router_sweep()
    shares = [round(sweep[t][0] * 100) for t in (-0.5, 0.0, 0.5, 1.0)]
    costs = [round(0.7 * sweep[t][0] + 0.1 * (1 - sweep[t][0]), 2) for t in (-0.5, 0.0, 0.5, 1.0)]
    kept = [round(sweep[t][1] * 100, 1) for t in (-0.5, 0.0, 0.5, 1.0)]
    assert shares == [81, 69, 56, 43]
    assert costs == [0.59, 0.52, 0.44, 0.36]
    assert kept == [0.2, 0.9, 2.7, 6.4]
    assert [round(sweep[t][1] / 0.4 * 100, 1) for t in (-0.5, 0.0, 0.5, 1.0)] == [0.6, 2.1, 6.7, 16.1]
    m = d.r8_router()
    assert round(m["share"], 2) == 0.55 and round(100 * m["load_rise"]) == 15 and round(100 * m["fallback_rise"]) == 80


def test_q9():
    r = d.long_context()
    assert round(r["kv_token"] / 1e3) == 262 and round(r["kv_gb"]) == 262
    assert round(r["room_gb"]) == 468 and round(r["fits_tokens"] / 1e6, 1) == 1.8
    assert r["linear"] == 1.4e17 and round(r["attention"] / 1e18, 2) == 1.05
    assert round(r["prefill_s"]) == 297 and round(r["reload_s"], 1) == 1.3
    assert round(r["per_question_500"], 1) == 0.6 and round(r["per_question_3"]) == 99
    assert round(r["rag_s"], 1) == 0.8
    assert round(1000 * r["kv_gb"] / 1e3) == 262
    assert 2 * 70e9 / 8 / 1e9 == 17.5
    q = d.r9_long_decode(reload_s=r["reload_s"])
    assert round(q["per_token_ms"], 1) == 16.8 and round(q["answer_s"], 1) == 8.4
    assert round(q["groups"]) == 32 and round(q["disk_reload_s"], 1) == 4.4 and int(q["docs_per_host"]) == 7


def test_q10():
    r = d.eval_service()
    assert r["ratings"] == 60_000 and r["rater_hours"] == 500 and round(r["raters"]) == 17
    assert round(r["audit_hours"]) == 67 and round(r["se_agree"] * 100, 1) == 2.8
    assert round(d.win_rate_items(), -2) == 3100
    assert round(2.8 * 0.5 / (1500 * 0.7) ** 0.5 * 100, 1) == 4.3
    o = d.r10_overfit()
    assert round(o["se_points"], 1) == 1.5 and round(o["max_sd"], 2) == 2.27 and round(o["optimism_points"], 1) == 3.5


def test_q11():
    mean, longest, busy, capped = d.rollout_lengths()
    assert round(mean, -2) == 1100 and round(longest, -1) == 8090 and round(busy * 100) == 14
    _, _, busy4, capped4 = d.rollout_lengths(cap=4096)
    assert round(busy4 * 100) == 26 and round(capped4 * 100) == 2
    t, gb = d.weight_sync()
    assert gb == 60 and round(t, 2) == 1.35
    assert d.sandboxes() == 128
    s = d.r11_split()
    assert round(s["tokens"] / 1e6, 2) == 1.13 and round(6 * 30e9 * s["tokens"] / 1e17, 1) == 2.0
    assert round(s["train_gpu"], 1) == 4.2 and round(s["kv_token"] / 1e3) == 197 and round(s["step_ms"], 1) == 14.6
    assert round(s["gen_tps"], -2) == 17_500 and round(s["gen_gpu"]) == 1 and round(s["gen_gpu_sync"]) == 8
    assert round(s["rm_gpu"], 1) == 1.1


def test_q12():
    r = d.release_gate()
    assert round(r["any_false"] * 100) == 92 and r["bonferroni"] == 0.001
    assert round(r["n_single"], -1) == 1570 and round(r["n_family"], -1) == 3410
    assert round(r["se_family"] * 100, 1) == 0.5
    g = d.eval_group_kv()
    assert g["kv_token"] == 327_680 and round(g["cache_gb_per_gpu"], 1) == 10.5 and round(g["step_ms"], 1) == 9.3
    assert round(g["tps"], -2) == 27_400 and 55 < g["minutes"] < 65  # about an hour
    assert round(50 * 3410 * 600 / 1e8, 1) == 1.0
    assert round(0.025 / r["se_family"]) == 5 and round((0.025 - 0.02) / r["se_family"]) == 1
    j = d.r12_gate()
    assert round(j["judge_tokens"] / 1e8, 1) == 5.1 and round(j["group_hours"]) == 5 and round(j["hours_on_groups"]) == 1
