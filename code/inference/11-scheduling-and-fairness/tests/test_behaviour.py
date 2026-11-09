"""Chapter 11's policies do what the prose says: VTC splits the weighted service when both tenants wait, the lift
stops a returning tenant from locking the other out, strict priority starves, the bucket's bound holds, chunks cut the
gap between tokens, and a resumed sampled request with its saved generator is the run never preempted."""
from pathlib import Path

import pytest
import torch
from lab.export import latency_model
from lab.kv import SPECIALS, KVCache, forward_cached
from lab.sampling import filter_logits
from lab.servesim import simulate
from lab.trace import poisson_trace

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, stop):
    src = (STEPS / step).read_text(encoding="utf8")
    ns: dict = {}
    exec(src[:src.index(stop)], ns)
    return ns


@pytest.fixture(scope="module")
def ns():
    out = load("s04_vtc.py", "for rate_b in")
    out.update({k: v for k, v in load("s14_token_bucket.py", "trace = two_tenants").items() if k == "Bucket"})
    out.update({k: v for k, v in load("s08_priority.py", "\n\nprint(\"B").items() if k == "Strict"})
    return out


def weighted(ns, records, start, end):
    got = [0, 0]
    for r in records:
        got[r.tenant] += ns["W_IN"] * r.prompt * (start <= r.start < end) + ns["W_OUT"] * sum(
            start <= t < end for t in r.times)
    return got


def test_vtc_halves_the_service_when_both_wait(ns):
    trace = ns["two_tenants"](60, 100, seconds=8.0)
    got = weighted(ns, simulate(trace, ns["VTC"](), ns["COST"], 8), 1.0, 7.0)
    assert abs(got[0] / sum(got) - 0.5) < 0.02
    rr = weighted(ns, simulate(trace, ns["RoundRobin"](), ns["COST"], 8), 1.0, 7.0)
    assert rr[0] / sum(rr) > 0.65  # fair in requests, not in tokens


def test_the_lift_stops_a_lockout(ns):
    a = poisson_trace(80, 16.0, prompt=96, output=(8, 16), seed=1, block=128, tenant=0)
    b = [r for r in poisson_trace(150, 12.0, prompt=(8, 24), output=(8, 24), seed=101, block=128, tenant=1) if r.t >= 6]
    trace = sorted(a + b, key=lambda r: r.t)
    for lift, longest in ((True, 0.5), (False, 3.0)):
        starts = sorted(r.start for r in simulate(trace, ns["VTC"](lift=lift), ns["COST"], 8) if r.tenant == 0)
        gap = max(y - x for x, y in zip(starts, starts[1:], strict=False))
        assert (gap < longest) if lift else (gap > longest)


def test_strict_priority_starves(ns):
    trace = ns["two_tenants"](20, 120, seconds=120.0)
    with pytest.raises(TimeoutError, match="requests still waiting at 20 s, the oldest since 0"):
        simulate(trace, ns["Strict"](), ns["COST"], 8, until=20.0)


def test_bucket_bound():
    src = (STEPS / "s14_token_bucket.py").read_text(encoding="utf8")
    ns: dict = {}
    exec(src[src.index("class Bucket"):src.index("trace = two_tenants")], ns)
    bucket, taken = ns["Bucket"](1000, 500), 0
    for i in range(400):
        if bucket.take(i * 0.01, 60) is None:
            taken += 60
    assert taken <= 500 + 1000 * 3.99 and taken > 0.9 * 1000 * 3.99
    assert bucket.take(4.0, 10_000).startswith("429: over 1000 tokens/s; retry in ")


def test_chunks_cut_the_gap(ns):
    trace = ns["two_tenants"](60, 20, seconds=6.0)

    def gap99(chunk):
        records = simulate(trace, ns["Continuous"](), ns["COST"], 8, chunk=chunk)
        gaps = sorted(y - x for r in records for x, y in zip(r.times, r.times[1:], strict=False))
        return gaps[int(0.99 * len(gaps))]

    assert gap99(64) < 0.6 * gap99(None)


def test_resume_with_the_saved_generator():
    model = latency_model()
    prompt = torch.tensor([[100 + (7 * i) % 300 for i in range(24)]])

    def stream(ids, n, g):
        cache, out = KVCache(model.cfg), []
        logits = forward_cached(model, ids, cache)[:, -1]
        for _ in range(n):
            logits[:, list(SPECIALS)] = float("-inf")
            token = torch.multinomial(filter_logits(logits, 0.8).softmax(dim=-1), 1, generator=g)
            out.append(int(token))
            logits = forward_cached(model, token, cache)[:, -1]
        return out

    whole = stream(prompt, 30, torch.Generator().manual_seed(7))
    g = torch.Generator().manual_seed(7)
    sent = stream(prompt, 15, g)
    rest = stream(torch.tensor([prompt[0].tolist() + sent]), 15, g)
    assert sent + rest == whole
