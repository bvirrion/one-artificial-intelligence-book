"""Every number in the worked answers of Book 21, chapter 17 (Designing LLM Systems): capacity, memory, cost and
failure arithmetic for twelve design prompts, with lab.clustersim for a checkpoint overhead and seeded simulations
for rollout lengths and router thresholds. The prompts' assumptions are the defaults of each function."""
import math

import numpy as np
from lab import clustersim as cs

PEAK = 1e15
BANDWIDTH = 3e12
DAY = 86_400


# 1. A fine-tuning service.
def finetune_service(params=8e9, examples=10_000, tokens=1_000, epochs=3, jobs=500, mfu=0.4, peak_factor=3,
                     rank=16, layers=32, d=4096):
    flops = 4 * params * examples * tokens * epochs  # forward, and backward through frozen weights
    hours = flops / (mfu * PEAK) / 3600
    busy = jobs * hours / 24
    adapter = 2 * rank * d * 2 * layers  # A and B on the query and value projections of every layer
    return {"flops": flops, "hours": hours, "busy": busy, "peak": busy * peak_factor,
            "adapter_params": adapter, "adapter_mb": adapter * 2 / 1e6, "store_10k_gb": 1e4 * adapter * 2 / 1e9}


# 2. A batch API on the interactive fleet's idle hours.
def batch_api(fleet=1000, mean_util=0.5, ceiling=0.8, params=34e9, gpus=2, kv_token=160e3, context=2000,
              input_tokens=2e9, output_tokens=2e8):
    idle = fleet * 24 * (ceiling - mean_util)
    weights = 2 * params / gpus
    room = gpus * (80e9 - weights - 4e9)
    batch = math.floor(room / (context * kv_token))
    step_mem = weights / BANDWIDTH
    step = max(step_mem, 2 * params * batch / gpus / PEAK)
    batch_tps = batch / step
    chat_tps = 64 / max(step_mem, 2 * params * 64 / gpus / PEAK)
    prefill_h = 2 * params * input_tokens / (0.5 * PEAK) / 3600
    decode_h = output_tokens / batch_tps * gpus / 3600
    return {"idle_h": idle, "batch": batch, "step_ms": step * 1e3, "batch_tps": batch_tps, "chat_tps": chat_tps,
            "ratio": batch_tps / chat_tps, "prefill_h": prefill_h, "decode_h": decode_h}


# 3. An experiment tracker.
def tracker(runs=50_000, metrics=200, every=10, steps=100_000, bytes_per=16, compression=5, live=2000, step_s=1.0):
    points = runs * metrics * steps // every
    raw = points * bytes_per
    return {"points": points, "raw_tb": raw / 1e12, "stored_gb": raw / compression / 1e9,
            "writes_per_s": live * metrics / (every * step_s), "plot_points": 1000 * steps // every,
            "plot_mb_downsampled": 1000 * 1000 * bytes_per / 1e6}


# 4. A pretraining data pipeline.
def minhash_detect(s, bands=16, rows=8):
    return 1 - (1 - s**rows) ** bands


def data_pipeline(pages=10e9, html_kb=50, text_kb=5, bytes_per_token=4, keep_lang=0.6, keep_quality=0.4 / 0.6,
                  dedup_removed=0.3, cpu_ms=20, cores=1000, clf_params=1e8, clf_tokens=512, mfu=0.4):
    tokens_raw = pages * text_kb * 1e3 / bytes_per_token
    kept = tokens_raw * keep_lang * keep_quality * (1 - dedup_removed)
    cpu_h = pages * cpu_ms / 1e3 / 3600
    clf_h = 2 * clf_params * clf_tokens * pages * keep_lang / (mfu * PEAK) / 3600
    return {"html_tb": pages * html_kb * 1e3 / 1e12, "text_tb": pages * text_kb * 1e3 / 1e12,
            "tokens_raw": tokens_raw, "tokens_kept": kept, "cpu_h": cpu_h, "days_on_cores": cpu_h / cores / 24,
            "clf_h": clf_h, "kept_tb_uint32": kept * 4 / 1e12}


# 5. The control plane of a long run.
def long_run(params=100e9, gpus=8192, mtbf_gpu=60_000.0, days=90, blocking_s=10.0, restart_h=10 / 60,
             write_gbps=20e9, d2h=25e9):
    m = mtbf_gpu / gpus
    ckpt = 14 * params
    c = blocking_s / 3600
    tau = math.sqrt(2 * c * m)
    first = c / tau + tau / (2 * m) + restart_h / m
    exact = cs.exact_overhead(tau, c, m, restart_h)
    return {"job_mtbf_h": m, "stops": days * 24 / m, "ckpt_tb": ckpt / 1e12, "d2h_ms": ckpt / gpus / d2h * 1e3,
            "write_s": ckpt / write_gbps, "tau_min": tau * 60, "first": first, "exact": exact,
            "lost_days": days * exact / (1 + exact), "rollback_share": 2 / (days * 24)}


# 6. A shared experiment pool: Erlang C.
def erlang_c(servers, load):
    """Probability that an arrival waits, for `servers` identical servers and offered load `load` (in servers)."""
    if load >= servers:
        return 1.0
    term, total = 1.0, 1.0
    for k in range(1, servers):
        term *= load / k
        total += term
    last = term * load / servers
    pw = last / (1 - load / servers)
    return pw / (total + pw)


def pool(rate=40.0, hours=3.0, size=8, slots=(125, 130, 140)):
    load = rate * hours
    out = {}
    for c in slots:
        pw = erlang_c(c, load)
        wait = pw * hours / (c - load)
        out[c] = (pw, wait * 60, load / c, c * size)
    return load, out


# 7. A multi-region chat fleet.
def regions(peak_tps=3e6, per_gpu=2000, n=3):
    base = peak_tps / per_gpu
    survive = base * n / (n - 1)
    return base, survive, survive / base


# 8. Routing between a small and a large model.
def routing(easy=0.6, hard_recall=0.9, easy_false=0.2, small=0.10, large=0.70):
    to_large = (1 - easy) * hard_recall + easy * easy_false
    cost = to_large * large + (1 - to_large) * small
    cascade = small + to_large * large
    worse = (1 - easy) * (1 - hard_recall)
    return {"to_large": to_large, "cost": cost, "saving": 1 - cost / large, "cascade": cascade, "worse": worse}


def router_sweep(n=100_000, hard=0.4, separation=2.0, thresholds=(-0.5, 0.0, 0.5, 1.0), seed=0):
    """A seeded router score: normal with mean `separation` on hard requests and 0 on easy ones. For each threshold,
    the share sent to the large model and the share of all requests that are hard and kept on the small one."""
    rng = np.random.default_rng(seed)
    is_hard = rng.random(n) < hard
    score = rng.normal(0, 1, n) + separation * is_hard
    out = {}
    for t in thresholds:
        large = score > t
        out[t] = (float(large.mean()), float((is_hard & ~large).mean()))
    return out


# 9. Long-context serving.
def long_context(params=70e9, layers=64, kv_heads=8, head=128, d=8192, tokens=1e6, gpus=8, questions=500,
                 retrieved=20_000, host_gbps=25e9):
    kv_token = 2 * layers * kv_heads * head * 2
    kv = kv_token * tokens
    room = gpus * (80e9 - 2 * params / gpus - 4e9)
    linear = 2 * params * tokens
    attention = 2 * layers * tokens**2 * d
    prefill_s = (linear + attention) / (gpus * 0.5 * PEAK)
    reload_s = kv / (gpus * host_gbps)
    rag_s = (2 * params * retrieved + 2 * layers * retrieved**2 * d) / (gpus * 0.5 * PEAK)
    return {"kv_token": kv_token, "kv_gb": kv / 1e9, "room_gb": room / 1e9, "fits_tokens": room / kv_token,
            "linear": linear, "attention": attention, "prefill_s": prefill_s, "reload_s": reload_s,
            "per_question_500": prefill_s / questions, "per_question_3": prefill_s / 3, "rag_s": rag_s}


# 10. An evaluation service for product teams.
def eval_service(teams=20, per_week=2, items=1500, seconds=30, judge_agree=0.8, audit=200):
    ratings = teams * per_week * items
    return {"ratings": ratings, "rater_hours": ratings * seconds / 3600,
            "raters": ratings * seconds / 3600 / 30, "audit_hours": teams * per_week * audit * seconds / 3600,
            "se_agree": math.sqrt(judge_agree * (1 - judge_agree) / audit)}


def win_rate_items(delta=0.03, ties=0.3, z=2.80):
    """Paired preferences: items for a win rate of 0.5 + delta among non-tied items, at 80 % power and 5 %."""
    return (z * 0.5 / delta) ** 2 / (1 - ties)


# 11. An RL rollout system.
def rollout_lengths(n=1024, median=800, sigma=0.8, cap=8192, iterations=500, seed=0):
    """Seeded lognormal rollout lengths, capped: the mean, the mean of the batch maximum, and the share of the
    generation fleet's time that is busy when every batch waits for its longest rollout."""
    rng = np.random.default_rng(seed)
    x = np.minimum(rng.lognormal(math.log(median), sigma, (iterations, n)), cap)
    return float(x.mean()), float(x.max(1).mean()), float(x.mean() / x.max(1).mean()), float((x >= cap).mean())


def weight_sync(params=30e9, link=50e9, latency_s=50e-6, hops=9, chunks=64):
    """Pipelined broadcast of bf16 weights down a tree of `hops` levels in `chunks` chunks."""
    size = 2 * params
    return size / link * (1 + (hops - 1) / chunks) + hops * latency_s, size / 1e9


# 12. A release gate.
def release_gate(metrics=50, alpha=0.05, discordant=0.08, drop=0.02):
    any_false = 1 - (1 - alpha) ** metrics
    n_single = ((1.96 + 0.84) * math.sqrt(discordant) / drop) ** 2
    z_bonf = 3.29  # two-sided 0.001 = 0.05 / 50
    n_family = ((z_bonf + 0.84) * math.sqrt(discordant) / drop) ** 2
    return {"any_false": any_false, "bonferroni": alpha / metrics, "n_single": n_single, "n_family": n_family,
            "se_family": math.sqrt(discordant / n_family)}


def eval_group(params=70e9, gpus=8, batch=256):
    """Decode throughput of a 70B evaluation group on the roofline, ignoring the cache."""
    step = max(2 * params / gpus / BANDWIDTH, 2 * params * batch / gpus / PEAK)
    return batch / step, step


def sandboxes(rollouts=1024, code_share=0.5, seconds=30, iteration_s=120):
    return rollouts * code_share * seconds / iteration_s


# Corrections after review: decode steps read the cache as well as the weights.
def batch_api_kv(params=34e9, gpus=2, kv_token=160e3, context=2000, chat_batch=64, output_tokens=2e8,
                 job_requests=50e6, job_in=1000, job_out=100):
    """llm-systems:2 with the cache read in every decode step, per accelerator of a pair."""
    weights = 2 * params / gpus
    batch = math.floor(gpus * (80e9 - weights - 4e9) / (context * kv_token))

    def step(b):
        return max((weights + b * context * kv_token / gpus) / BANDWIDTH, 2 * params * b / gpus / PEAK)

    batch_tps, chat_tps = batch / step(batch), chat_batch / step(chat_batch)
    job_prefill_h = 2 * params * job_requests * job_in / (0.5 * PEAK) / 3600
    job_decode_h = job_requests * job_out / batch_tps * gpus / 3600
    evict_s = batch * context * 2 * params / (gpus * 0.5 * PEAK)  # prefill lost when a full pair is evicted
    return {"batch": batch, "step_ms": step(batch) * 1e3, "chat_ms": step(chat_batch) * 1e3, "batch_tps": batch_tps,
            "chat_tps": chat_tps, "ratio": batch_tps / chat_tps, "decode_h": output_tokens / batch_tps * gpus / 3600,
            "job_prefill_h": job_prefill_h, "job_decode_h": job_decode_h, "evict_s": evict_s}


def eval_group_kv(params=70e9, gpus=8, batch=256, layers=80, kv_heads=8, head=128, context=1000, tokens=1.02e8):
    """llm-systems:12 with the cache: a 70B model with 8 key-value heads, contexts of about 1,000 tokens."""
    kv_token = 2 * layers * kv_heads * head * 2
    step = max((2 * params + batch * context * kv_token) / gpus / BANDWIDTH, 2 * params * batch / gpus / PEAK)
    return {"kv_token": kv_token, "cache_gb_per_gpu": batch * context * kv_token / gpus / 1e9, "step_ms": step * 1e3,
            "tps": batch / step, "minutes": tokens / (batch / step) / 60}


# Rounds 4 and 5: the bottleneck and the failures, prompt by prompt.
def r1_adapters(params=8e9, adapter_mb=16.8, batch=64, distinct=64, active=2000, per_replica_tps=None):
    """Serving many adapters: one batch mixes `distinct` adapters, each read once per step."""
    weights = 2 * params
    extra = distinct * adapter_mb * 1e6
    flops_share = 2 * 8.4e6 / (2 * params)
    return {"weights_gb": weights / 1e9, "extra_gb": extra / 1e9, "extra_share": extra / weights,
            "step_ms": (weights + extra) / BANDWIDTH * 1e3, "flops_share": flops_share,
            "replicas_if_dedicated": active, "replicas_shared": math.ceil(active / distinct)}


def r2_evictions(pairs=500, per_day=20, evict_s=35.6, spare_h=7200):
    lost_pair_h = pairs * per_day * evict_s / 3600
    return {"lost_pair_h": lost_pair_h, "lost_gpu_h": 2 * lost_pair_h, "share": 2 * lost_pair_h / spare_h}


def r3_reads(users=100, runs=1000, points=1000, values=3, bytes_per=16, refresh_s=60, live=2000, total=50_000):
    per_query = runs * points * values * bytes_per
    return {"query_mb": per_query / 1e6, "mb_per_s": users * per_query / refresh_s / 1e6,
            "live_share": live / total, "buffer_mb_per_h": 200 / 10 * bytes_per * 3600 / 1e6}


def r4_dedup(pages=10e9, keep_lang=0.6, keep_quality=2 / 3, hashes=128, bands=16, key_bytes=16, eval_tokens=1e8,
             sample=0.01, cpu_h=55_556, clf_h=427):
    docs = pages * keep_lang * keep_quality
    bits = -math.log(0.01) / math.log(2) ** 2  # Bloom filter bits per element at 1 % false positives
    return {"docs": docs, "signatures_tb": docs * hashes * 4 / 1e12, "shuffle_tb": docs * bands * key_bytes / 1e12,
            "bloom_mb": eval_tokens * bits / 8 / 1e6, "sample_pages": pages * sample, "sample_cpu_h": cpu_h * sample,
            "sample_clf_h": clf_h * sample}


def r5_restart(mtbf_h=7.32, restart_h=10 / 60, days=90, repair_h=48, gpus_per_node=8, ckpt_tb=1.4, write_s=70,
               interval_min=12.1, recent=5):
    restart_share = restart_h / mtbf_h
    stops_per_day = 24 / mtbf_h
    return {"restart_share": restart_share, "saved_days_half": days * restart_share / 2,
            "stops_per_day": stops_per_day, "nodes_out": stops_per_day * repair_h / 24,
            "storage_busy": write_s / (interval_min * 60), "storage_tb": ckpt_tb * (recent + days)}


def r6_month_end(rate=48.0, hours=3.0, slots=(140, 150, 155, 160)):
    load = rate * hours
    return load, {c: erlang_c(c, load) for c in slots}


def r7_regions(weights_gb=140, wan_gbps=1.25, per_region=750, store_gbps=100, survive=2250, base=1500, eu_share=1 / 3,
               p0=0.01, p1=0.015):
    wan_s = weights_gb / wan_gbps
    fanout_s = per_region * weights_gb / store_gbps
    spare = (survive - base) * 24
    eu_alone = eu_share * base * 2  # an EU-only pair of zones, each able to carry all EU traffic
    z = 1.96 + 0.84
    canary = z**2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p1 - p0) ** 2
    return {"wan_s": wan_s, "fanout_min": fanout_s / 60, "spare_gpu_h": spare, "eu_pair": eu_alone,
            "canary_requests": canary}


def r8_router(hard=0.5, recall=0.9, easy_false=0.2, base_share=0.48, small=0.10, large=0.70):
    share = hard * recall + (1 - hard) * easy_false
    return {"share": share, "load_rise": share / base_share - 1, "fallback_rise": large / 0.388 - 1}


def r9_long_decode(kv_gb=262, weights_gb=140, gpus=8, answer=500, docs=200, q_per_min=1.0, reload_s=1.31,
                   disk_gbps=60, host_tb=2.0):
    per_token = (kv_gb + weights_gb) / gpus / (BANDWIDTH / 1e9)
    busy = reload_s + answer * per_token
    rate = docs * q_per_min / 60
    return {"per_token_ms": per_token * 1e3, "answer_s": answer * per_token, "busy_s": busy, "groups": rate * busy,
            "disk_reload_s": kv_gb / disk_gbps, "docs_per_host": host_tb * 1e3 / kv_gb}


def expected_max(n, trials=200_000, seed=0):
    rng = np.random.default_rng(seed)
    return float(rng.standard_normal((trials, n)).max(1).mean())


def r10_overfit(items=1500, ties=0.3, comparisons=52):
    se = 0.5 / math.sqrt(items * (1 - ties))
    m = expected_max(comparisons, trials=20_000)
    return {"se_points": 100 * se, "max_sd": m, "optimism_points": 100 * se * m}


def r11_split(params=30e9, rollouts=1024, mean_len=1100, iteration_s=120, mfu=0.4, layers=48, kv_heads=8, head=128,
              gpus=2, batch=256, rm_params=30e9, sync_busy=0.14):
    """llm-systems:11: accelerators needed per iteration by the trainer, the generators and a reward model."""
    tokens = rollouts * mean_len
    train_gpu = 6 * params * tokens / (mfu * PEAK) / iteration_s
    kv_token = 2 * layers * kv_heads * head * 2
    step = max((2 * params + batch * mean_len / 2 * kv_token) / gpus / BANDWIDTH, 2 * params * batch / gpus / PEAK)
    gen_tps = batch / step
    gen_gpu = tokens / iteration_s / gen_tps * gpus
    rm_gpu = 2 * rm_params * tokens / (0.5 * PEAK) / iteration_s
    return {"tokens": tokens, "train_gpu": train_gpu, "kv_token": kv_token, "step_ms": step * 1e3, "gen_tps": gen_tps,
            "gen_gpu": gen_gpu, "gen_gpu_sync": gen_gpu / sync_busy, "rm_gpu": rm_gpu}


def r12_gate(metrics=50, items=3410, calls=2, judge_tokens=1500, judge_params=70e9, gpus=8, groups=5):
    """llm-systems:12: grading every answer twice with a 70B judge, as prefill on evaluation groups."""
    tokens = metrics * items * calls * judge_tokens
    hours = 2 * judge_params * tokens / (gpus * 0.5 * PEAK) / 3600
    return {"judge_tokens": tokens, "group_hours": hours, "hours_on_groups": hours / groups}
