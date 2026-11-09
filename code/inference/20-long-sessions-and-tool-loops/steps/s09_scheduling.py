import random

import numpy as np
from lab.servesim import Continuous, Cost, latency_report, simulate
from lab.trace import Request

COST = Cost(0.008, 0.0004, prefill_per_token=0.00004)  # invented: 30,000 tokens in 1.2 s


def mixed(seconds=600, chat=1.5, agent=1.5, cold=0.05, seed=20):
    """Chat requests (tenant 0) and agent turns (tenant 1): a warm turn prefills only its new
    tokens, a cold resume, whose cache has expired, its whole context of about 30,000."""
    rng, out, t = random.Random(seed), [], 0.0
    while (t := t + rng.expovariate(chat + agent)) < seconds:
        if rng.random() < chat / (chat + agent):
            out.append(Request(t, rng.randint(200, 2000), rng.randint(100, 400), 0))
        else:
            n = rng.randint(20_000, 40_000) if rng.random() < cold else rng.randint(400, 1500)
            out.append(Request(t, n, rng.randint(30, 90), 1))
    return out


if __name__ == "__main__":
    trace = mixed()
    resumes = [i for i, r in enumerate(trace) if r.prompt > 10_000]
    print(f"{len(trace)} requests, {len(resumes)} of them cold resumes")
    print("prefill          chat ITL p50   p99  max (ms)   cold resume TTFT p50 (s)")
    for chunk in (None, 2048, 512):
        records = simulate(trace, Continuous(), COST, slots=32, chunk=chunk)
        chat = latency_report([r for r in records if r.tenant == 0])["itl"]
        worst = max(np.diff(r.times).max() for r in records
                    if r.tenant == 0 and len(r.times) > 1)
        ttft = np.median([records[i].first - records[i].arrival for i in resumes])
        name = "whole" if chunk is None else f"chunks of {chunk}"
        print(f"{name:14} {1000 * chat[50]:12.1f}"
              f" {1000 * chat[99]:5.0f} {1000 * worst:5.0f} {ttft:22.2f}")
