"""Every number in the worked answers of Book 21, chapter 18 (Designing Applied Systems): index sizes, token budgets,
cost per request, error compounding, staffing queues and sample sizes for twelve design prompts on products built on
models. The prompts' assumptions are the defaults of each function."""
import math

PEAK = 1e15
BANDWIDTH = 3e12


def price(tokens_in, tokens_out, p_in=3.0, p_out=15.0):
    """Dollars for one call at prices in dollars per million tokens."""
    return (tokens_in * p_in + tokens_out * p_out) / 1e6


# 1. Search over a company's documents, with permissions.
def company_index(docs=2e6, tokens_per_doc=3000, chunk=500, overlap=100, dim=1024, encoder=3e8, mfu=0.4):
    stride = chunk - overlap
    chunks = docs * tokens_per_doc / stride
    embedded_tokens = chunks * chunk
    hours = 2 * encoder * embedded_tokens / (mfu * PEAK) / 3600
    return {"chunks": chunks, "fp16_gb": chunks * dim * 2 / 1e9, "int8_gb": chunks * dim / 1e9, "hours": hours,
            "daily_changed_chunks": 0.01 * chunks}


def none_visible(share=0.05, k=50):
    """Chance that none of the k nearest chunks is one the user may read, if a share of chunks is visible."""
    return (1 - share) ** k


# 2. A support assistant over a knowledge base.
def support_kb(tickets=40_000, deflect=0.3, agent_cost=6.0, tokens_in=4000, tokens_out=300):
    per = price(tokens_in, tokens_out)
    return {"per_conversation": per, "model_month": tickets * per, "saved_month": tickets * deflect * agent_cost}


def two_proportion_n(p=0.2, delta=0.03, z=2.80):
    """Per arm, to detect a change of delta in a rate near p at 5 % two-sided and 80 % power."""
    return z**2 * 2 * p * (1 - p) / delta**2


# 3. Search over code.
def code_index(lines=20e6, tokens_per_line=10, functions=4e5, dim=1024, encoder=3e8, mfu=0.4, commits=500,
               files_per_commit=4, questions=300, recall=0.7):
    tokens = lines * tokens_per_line
    return {"tokens": tokens, "vectors_gb": functions * dim * 2 / 1e9,
            "reindex_min": 2 * encoder * tokens / (mfu * PEAK) / 60, "files_per_day": commits * files_per_commit,
            "se_recall": math.sqrt(recall * (1 - recall) / questions)}


# 4. A coding agent that fixes broken builds.
def ci_agent(failures=3000, real=0.6, calls=30, tokens_in=20_000, tokens_out=1000, ci_cost=0.125, propose=0.35,
             accept=0.30, review_min=5, hour=100.0, saved_min=20):
    attempts = failures * real
    model = price(calls * tokens_in, calls * tokens_out)
    attempt = model + ci_cost
    per_accept_compute = attempt / accept
    per_accept_review = review_min / 60 * hour * propose / accept
    return {"attempts": attempts, "model": model, "attempt": attempt, "compute_per_accept": per_accept_compute,
            "review_per_accept": per_accept_review, "total_per_accept": per_accept_compute + per_accept_review,
            "value": saved_min / 60 * hour, "accepted_per_day": attempts * accept}


# 5. A browsing research assistant.
def research(sub=5, searches=8, pages=4, page_tokens=8000, fetch_s=2.0, read_s=5.0, parallel=16, synth_in=100_000,
             synth_out=5000, small=(0.25, 1.25)):
    n = sub * searches * pages  # pages read
    reading_large = price(n * page_tokens, n * 300)
    reading_small = price(n * page_tokens, n * 300, *small)
    synth = price(synth_in, synth_out)
    serial = n * (fetch_s + read_s)
    return {"pages": n, "read_tokens": n * page_tokens, "large": reading_large, "small": reading_small,
            "synth": synth, "serial_min": serial / 60, "parallel_s": serial / parallel}


def claims_with_error(claims=60, wrong=0.08, caught=0.9):
    residual = wrong * (1 - caught)
    return residual, residual * claims, 1 - (1 - residual) ** claims


# 6. An operations agent with approvals.
def approvals(requests=20_000, below=0.85, minutes=1.0, shift_h=8, canary=0.01, catch=0.9, days=7):
    reviewed = requests * (1 - below)
    hours = reviewed * minutes / 60
    canaries = reviewed * canary * days
    return {"reviewed": reviewed, "hours": hours, "people": hours / shift_h, "canaries_week": canaries,
            "se_catch": math.sqrt(catch * (1 - catch) / canaries)}


# 7. A multi-step workflow.
def chain(p=0.97, steps=5, catch=0.8):
    single = p**steps
    step = p + (1 - p) * catch * p
    return single, step, step**steps


def misclassified_real(flaky_fail=0.2, reruns=3):
    """A flaky test failing with this probability fails every rerun, and so looks real, with this chance."""
    return flaky_fail**reruns


# 8. An extraction service for a lender.
def extraction(docs=200_000, pages=12, fields=30, field_acc=0.98, days=30, peak=3, tokens_in=1500, tokens_out=200,
               small=(1.0, 4.0), escalate=0.15, large_factor=5, review_share=0.2, review_s=10, fte_h=160):
    per_hour = docs * pages / (days * 24)
    page_small = price(tokens_in, tokens_out, *small)
    page = page_small + escalate * large_factor * page_small
    review_h = docs * fields * review_share * review_s / 3600
    return {"pages_per_hour": per_hour, "peak": per_hour * peak, "page_small": page_small, "page": page,
            "doc": page * pages, "all_right": field_acc**fields, "review_h": review_h, "fte": review_h / fte_h}


# 9. A support assistant for a customer, with human agents behind it.
def erlang_c(servers, load):
    if load >= servers:
        return 1.0
    term, total = 1.0, 1.0
    for k in range(1, servers):
        term *= load / k
        total += term
    last = term * load / servers
    pw = last / (1 - load / servers)
    return pw / (total + pw)


def staffing(chats=50_000, handoff=0.35, peak_share=0.12, handle_min=8.0, target_s=60.0, target=0.8):
    arrivals = chats * handoff * peak_share  # an hour
    load = arrivals * handle_min / 60
    c = math.floor(load) + 1
    while True:
        late = erlang_c(c, load) * math.exp(-(c - load) * target_s / (handle_min * 60))
        if 1 - late >= target:
            return arrivals, load, c, 1 - late
        c += 1


# 10. A regulated customer: discharge letters.
def clinical(letters=3000, tokens_in=20_000, tokens_out=1000, params=70e9, gpus=8, years=10, bytes_per_token=4,
             record_extra=5000):
    tin, tout = letters * tokens_in, letters * tokens_out
    prefill_s = 2 * params * tin / (gpus * 0.5 * PEAK)
    record = tokens_in * bytes_per_token + tokens_out * bytes_per_token + record_extra
    return {"tokens_in": tin, "tokens_out": tout, "prefill_s": prefill_s,
            "audit_tb": letters * 365 * years * record / 1e12, "record_kb": record / 1e3}


def zero_found_bound(n, confidence=0.95):
    """Upper bound on a rate when none of n checked items shows it."""
    return 1 - (1 - confidence) ** (1 / n)


# 11. A feature on a cost limit.
def cost_limit(requests=3e6, budget=20_000.0, system=3000, context=3000, out=400, cached=0.1, small_share=0.7,
               small=(0.25, 1.25)):
    base = price(system + context, out)
    cached_call = (system * 3.0 * cached + context * 3.0 + out * 15.0) / 1e6
    small_call = price(system + context, out, *small)
    mixed = small_share * small_call + (1 - small_share) * cached_call
    return {"target": budget / requests, "base": base, "base_month": base * requests, "over": base * requests / budget,
            "cached": cached_call, "small": small_call, "mixed": mixed, "mixed_month": mixed * requests}


# 12. An on-premises deployment.
def on_prem(params=70e9, gpus=8, layers=80, kv_heads=8, head=128, context=4096, users=2000, requests_per_day=30,
            hours=8, out_tokens=400, token_s=0.03, seqs=500):
    kv_token = 2 * layers * kv_heads * head * 2
    weights16 = 2 * params / gpus
    room16 = gpus * (80e9 - weights16 - 4e9)
    weights4 = 0.5 * params / gpus
    room4 = gpus * (80e9 - weights4 - 4e9)
    rate = users * requests_per_day / (hours * 3600)
    active = rate * out_tokens * token_s
    return {"kv_token": kv_token, "need_500_gb": seqs * context * kv_token / 1e9, "room16_gb": room16 / 1e9,
            "fit16": room16 / (context * kv_token), "room4_gb": room4 / 1e9, "fit4": room4 / (context * kv_token),
            "step_ms": weights16 / BANDWIDTH * 1e3, "rate": rate, "active": active}


# Rounds 4 and 5: the bottleneck and the failures, prompt by prompt.
def r1_search_load(employees=50_000, per_day=10, work_h=8, peak=3, rerank=3e8, top=50, tokens=600, mfu=0.4, shown=10):
    qps = employees * per_day / (work_h * 3600) * peak
    rerank_s = 2 * rerank * top * tokens / (mfu * PEAK)
    return {"qps": qps, "rerank_ms": rerank_s * 1e3, "rerank_gpus": qps * rerank_s, "checks_per_s": qps * shown}


def sample_for_rate(p=0.05, half_width=0.02, z=1.96):
    return z**2 * p * (1 - p) / half_width**2


def r3_trigram(lines=20e6, bytes_per_line=40, index_factor=3):
    text = lines * bytes_per_line
    return {"text_gb": text / 1e9, "index_gb": text * index_factor / 1e9}


def r4_ci(attempts=1800, propose=0.35, review_min=5, failures=3000, reruns=3, ci_cost=0.125, accepted=540,
          attempt=2.375, value=100 / 3):
    review_h = attempts * propose * review_min / 60
    breakeven = (attempt + review_min / 60 * 100 * propose) / value
    rerun_cost = failures * reruns * ci_cost
    return {"proposals": attempts * propose, "review_h": review_h, "breakeven": breakeven, "rerun_day": rerun_cost,
            "rerun_per_accept": rerun_cost / accepted}


def r5_fetch(reports=1000, pages=160, per_domain=20, domain_rps=1.0):
    return {"fetches": reports * pages, "per_s": reports * pages / 86_400, "domain_wait_s": per_domain / domain_rps}


def r6_refunds(requests=20_000, below=0.85, audit=0.01, error=0.02, days=7, holiday=3, minutes=1.0, shift_h=8):
    auto = requests * below
    sample = auto * audit * days
    holiday_h = requests * holiday * (1 - below) * minutes / 60
    return {"auto": auto, "audit_day": auto * audit, "se_points": 100 * math.sqrt(error * (1 - error) / sample),
            "holiday_h": holiday_h, "holiday_people": holiday_h / shift_h}


def r7_claims(claims=5000, steps=5, tokens_in=8000, tokens_out=500, retry=0.007, payout_share=0.2, review_min=3,
              shift_h=8):
    per_step = price(tokens_in, tokens_out)
    per_claim = steps * per_step * (1 + retry)
    review_h = claims * payout_share * review_min / 60
    return {"per_step": per_step, "per_claim": per_claim, "day": claims * per_claim, "review_h": review_h,
            "people": review_h / shift_h}


def r8_peak_review(review_h=3333.3, hours=720, peak=3, fte=20.8):
    avg = review_h / hours
    return {"avg_on_duty": avg, "peak_on_duty": avg * peak, "peak_fte": fte * peak}


def r9_concurrency(handle_min=10.0, per_agent=2, shrinkage=0.3):
    arrivals, load, slots, met = staffing(handle_min=handle_min)
    agents = math.ceil(slots / per_agent)
    _, _, single, _ = staffing()
    return {"load_slots": load, "slots": slots, "agents": agents, "rostered": agents / (1 - shrinkage),
            "single_rostered": single / (1 - shrinkage)}


def r10_clinician(letters=3000, review_min=5, write_min=15):
    return {"review_h": letters * review_min / 60, "saved_h": letters * (write_min - review_min) / 60}


def r11_self_host(params=8e9, tokens_in=6000, tokens_out=400, batch=64, calls=9e6, hour=2.0):
    prefill_s = 2 * params * tokens_in / (0.5 * PEAK)
    step = max(2 * params / BANDWIDTH, 2 * params * batch / PEAK)
    decode_s = tokens_out * step / batch
    per_call_s = prefill_s + decode_s
    return {"prefill_s": prefill_s, "decode_s": decode_s, "per_call_s": per_call_s,
            "per_call_cents": per_call_s * hour / 3600 * 100, "month_h": calls * per_call_s / 3600,
            "month_cost": calls * per_call_s / 3600 * hour}


def r12_burst(rate=2.083, burst=3, out_tokens=400, token_s=0.03):
    return {"burst_rate": rate * burst, "active": rate * burst * out_tokens * token_s}
