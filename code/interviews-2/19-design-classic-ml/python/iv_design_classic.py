"""Every number in the worked answers of Book 21, chapter 19 (Designing Classic ML Systems): traffic and scoring
load, funnel products, decay of freshness, ranking cost, auction allocation, a seeded budget-pacing simulation, a
moderation cascade at a base rate, a seeded review-queue simulation and sample sizes. The prompts' assumptions are
the defaults of each function."""
import math

import numpy as np

PEAK = 1e15


def price(tokens_in, tokens_out, p_in=3.0, p_out=15.0):
    return (tokens_in * p_in + tokens_out * p_out) / 1e6


# 1. A short-video feed.
def feed(users=50e6, requests=40, peak=2, candidates=500, item_flops=1e8, mfu=0.3, shown=10, new_items=1e6,
         explore=0.05, ctr=0.02):
    qps = users * requests / 86_400
    scores = qps * candidates
    accel = scores * item_flops / (mfu * PEAK)
    impressions = users * requests * shown
    per_new = impressions * explore / new_items
    return {"qps": qps, "peak_qps": qps * peak, "scores": scores, "accel": accel, "peak_accel": accel * peak,
            "impressions": impressions, "per_new": per_new, "se_ctr": math.sqrt(ctr * (1 - ctr) / per_new)}


# 2. A two-sided marketplace.
def booking(click, request, accept):
    return click * request * accept


def design_effect(m=5000, rho=0.01, n=1e6):
    deff = 1 + (m - 1) * rho
    return deff, n / deff


# 3. A news recommender.
def news(half_life_h=6.0, first_h=2.0, nightly_h=12.0):
    early = 1 - 2 ** (-first_h / half_life_h)
    left_after_night = 2 ** (-nightly_h / half_life_h)
    return early, left_after_night


# 4. Product search.
def product_search(qps=5000, candidates=1000, trees=500, depth=8, ns_per_node=2.0, cores_per_box=32):
    nodes = trees * depth
    core_s = qps * candidates * nodes * ns_per_node * 1e-9
    per_query_ms = candidates * nodes * ns_per_node * 1e-6
    return {"scores": qps * candidates, "cores": core_s, "boxes": core_s / cores_per_box, "per_query_ms": per_query_ms}


# 5. Legal search with a language model in the loop.
def legal(queries=200_000, docs_reranked=20, doc_tokens=1000, top=5, answer=400):
    full = queries * price(docs_reranked * doc_tokens, answer)
    small = queries * price(top * doc_tokens, answer)
    return full, small


def judging(queries=200, depth=20, minutes=3):
    judgments = queries * depth
    return judgments, judgments * minutes / 60


# 6. Query understanding.
def query_parse(queries=100e6, head_share=0.6, tokens_in=200, tokens_out=30, small=(0.25, 1.25)):
    tail = queries * (1 - head_share)
    return tail, tail * price(tokens_in, tokens_out, *small)


# 7. Click prediction.
def click_data(impressions=10e9, ctr=0.01, keep=0.05, row_bytes=200):
    clicks = impressions * ctr
    kept = clicks + keep * (impressions - clicks)
    return {"raw_tb": impressions * row_bytes / 1e12, "clicks": clicks, "kept": kept,
            "kept_tb": kept * row_bytes / 1e12}


def recalibrate(q, keep=0.05):
    """True probability from a model trained with negatives kept at rate `keep`."""
    return q / (q + (1 - q) / keep)


def late_clicks(mean_min=2.0, window_min=5.0):
    return 1 - math.exp(-window_min / mean_min)


# 8. Auction inputs.
def auction(bid_a=2.00, ctr_a=0.02, bid_b=1.00, ctr_b=0.05, true_b=0.0385):
    ecpm_a, ecpm_b = 1000 * bid_a * ctr_a, 1000 * bid_b * ctr_b
    cpc_b = bid_a * ctr_a / ctr_b
    return {"ecpm_a": ecpm_a, "ecpm_b": ecpm_b, "cpc_b": cpc_b, "true_ecpm_b": 1000 * bid_b * true_b,
            "rev_b_true": cpc_b * true_b * 1000, "rev_a": 1000 * bid_b * true_b}


# 9. Budget pacing.
def profile(hours=24, amplitude=0.6, peak_hour=20):
    h = np.arange(hours) + 0.5
    w = 1 + amplitude * np.cos(2 * np.pi * (h - peak_hour) / 24)
    return w / w.mean()


def pacing(budget=10_000.0, full_rate=2500.0, policy="none", noise=0.2, step_min=15, seed=0, detail=False):
    """Spend over a day. `full_rate` is the spend an hour when the advertiser enters every auction it could win at the
    average hour. Policies: none, uniform (remaining budget over the remaining hours, as if traffic were flat), and
    profile (remaining budget over the remaining expected traffic). Returns the spend and the hour the budget ran out
    (24 if it did not)."""
    rng = np.random.default_rng(seed)
    w = profile()
    steps = 24 * 60 // step_min
    per_step = np.repeat(w, 60 // step_min) * full_rate * step_min / 60
    actual = per_step * rng.lognormal(-noise**2 / 2, noise, steps)
    spent, out = 0.0, 24.0
    by_step = np.zeros(steps)
    for i in range(steps):
        left = budget - spent
        if left <= 0:
            break
        if policy == "none":
            p = 1.0
        elif policy == "uniform":
            p = min(1.0, left / (full_rate * (steps - i) * step_min / 60))
        else:
            p = min(1.0, left / per_step[i:].sum())
        s = min(left, p * actual[i])
        by_step[i] = s
        spent += s
        if spent >= budget - 1e-9 and out == 24.0:
            out = (i + 1) * step_min / 60
    if detail:
        return spent, out, by_step.reshape(24, -1).sum(1)
    return spent, out


def evening(hours=slice(17, 24)):
    """Share of the day's traffic in the evening hours, and the share of the budget the two pacers spend there."""
    traffic = float(profile()[hours].sum() / 24)
    uni = pacing(policy="uniform", detail=True)[2]
    pro = pacing(policy="profile", detail=True)[2]
    return traffic, float(uni[hours].sum() / uni.sum()), float(pro[hours].sum() / pro.sum())


# 10. A moderation cascade.
def cascade(posts=1e9, base=0.001, flag=0.02, recall1=0.95, recall2=0.9, fpr2=0.01, tokens=500,
            small=(0.25, 1.25)):
    bad = posts * base
    flagged = posts * flag
    tp1 = bad * recall1
    fp1 = flagged - tp1
    tp2, fp2 = tp1 * recall2, fp1 * fpr2
    return {"bad": bad, "flagged": flagged, "tp1": tp1, "fp1": fp1, "llm_cost": flagged * price(tokens, 0, *small),
            "tp2": tp2, "fp2": fp2, "precision": tp2 / (tp2 + fp2), "recall": tp2 / bad,
            "precision1": tp1 / flagged, "missed": bad - tp1, "miss_rate": (bad - tp1) / (posts - flagged),
            "labels_for_100": 100 / ((bad - tp1) / (posts - flagged))}


# 11. Review queues.
def reviewers(items=200_000, seconds=30, shift_h=8, exposure_h=6):
    hours = items * seconds / 3600
    return hours, hours / shift_h, hours / exposure_h


def review_queue(n=40_000, rate=5000.0, reach_sigma=1.5, noise=0.5, seed=0):
    """A backlog of n items reviewed at `rate` an hour, in arrival order or by predicted harm (calibrated violation
    probability times a noisy predicted reach). Returns the violating views before review under both orders, their
    ratio, and the longest wait under priority in hours."""
    rng = np.random.default_rng(seed)
    p = rng.beta(1, 4, n)
    bad = rng.random(n) < p
    reach = rng.lognormal(math.log(10), reach_sigma, n)
    guess = reach * rng.lognormal(0, noise, n)
    t = (np.arange(n) + 1) / rate
    fifo = float((bad * reach * t).sum())
    order = np.argsort(-(p * guess))
    t_pri = np.empty(n)
    t_pri[order] = t
    pri = float((bad * reach * t_pri).sum())
    return fifo, pri, fifo / pri, float(t_pri.max())


# 12. Appeals.
def appeals(removals=1e6, appeal=0.03, overturn=0.2, minutes=2, audit=2000, fp=0.1):
    a = removals * appeal
    return {"appeals": a, "overturned": a * overturn, "hours": a * minutes / 60,
            "se_audit": math.sqrt(fp * (1 - fp) / audit), "audit_hours": audit * minutes / 60}


# Rounds 4 and 5: the bottleneck and the failures, prompt by prompt.
def r1_features(qps=23_148, candidates=500, item_kb=2.0, active_items=10e6, peak=2):
    per_request = candidates * item_kb * 1e3
    return {"request_mb": per_request / 1e6, "gb_per_s": qps * per_request / 1e9,
            "peak_gb_per_s": peak * qps * per_request / 1e9, "item_table_gb": active_items * item_kb * 1e3 / 1e9}


def r2_acceptance(searches=2e6, shown=30, click=0.10, request=0.20, hosts=1e6, days=30):
    requests = searches * shown * click * request
    per_host = requests * days / hosts
    return {"requests_day": requests, "per_host_month": per_host, "se_points": 100 * math.sqrt(0.25 / per_host)}


def r3_news(readers=10e6, sessions=5, candidates=1000, us_per=8.0, base=0.40, lift=0.01, z=2.80):
    scores = readers * sessions * candidates / 86_400
    delta = base * lift
    return {"scores_per_s": scores, "cores": scores * us_per * 1e-6,
            "per_arm": z**2 * 2 * base * (1 - base) / delta**2}


def r4_index(products=50e6, dims=256):
    return products * dims / 1e9


def r5_latency(top=100, tokens=1000, reranker=1e8, mfu=0.4, answer=400, token_s=0.03):
    return {"rerank_s": 2 * reranker * top * tokens / (mfu * PEAK), "summary_s": answer * token_s}


def r6_tagger(queries=100e6, head=0.6, ms=5.0):
    tail_qps = queries * (1 - head) / 86_400
    return {"qps": queries / 86_400, "tail_qps": tail_qps, "cores": tail_qps * ms / 1e3}


def r7_join(impressions=10e9, row_bytes=200, window_min=(5, 30)):
    rate = impressions / 86_400
    return {"rate": rate, **{f"buffer_gb_{w}": rate * w * 60 * row_bytes / 1e9 for w in window_min}}


def r8_calibration(clicks=(2000, 20)):
    return {c: 100 / math.sqrt(c) for c in clicks}


def r9_lag(full_rate=2500.0, peak=1.6, lag_min=5, budget=10_000.0):
    over = full_rate * peak * lag_min / 60
    return over, over / budget


def r10_humans(middle=0.30, seconds=30, shift_h=8):
    c = cascade()
    out = c["tp2"] + c["fp2"]
    items = middle * out
    hours = items * seconds / 3600
    return {"second_out": out, "middle": items, "hours": hours, "people": hours / shift_h}


def r11_backlog(items=200_000, surge=3, hours=4, headroom=0.2):
    per_hour = items / 24
    excess = (surge - 1) * per_hour * hours
    return {"per_hour": per_hour, "excess": excess, "clear_h": excess / (headroom * per_hour)}


def headcount(on_duty=277.8, week_days=7, work_days=5):
    return on_duty * week_days / work_days


def r12_appeals(removals=2e6, appeal=0.03, minutes=2, fp=0.1, audit=2000):
    a = removals * appeal
    se = math.sqrt(fp * (1 - fp) / audit)
    return {"appeals": a, "hours": a * minutes / 60, "se_points": 100 * se, "ci_points": 196 * se}
