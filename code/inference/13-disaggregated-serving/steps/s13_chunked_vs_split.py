import heapq
from dataclasses import replace

import numpy as np
from lab.servesim import Continuous, Cost, simulate
from lab.trace import poisson_trace

# A 6.7B model at 16 bits on A100 SXM GPUs (the datasheet): 13.4 GB of weights read per decode
# step at 2,039 GB/s, 0.52 MB of keys and values per token, 13.4 GFLOPs a token at 156 TFLOP/s.
GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)  # half the peak for prefill: an assumption
KV_PER_TOKEN, SLOTS = 524_288, 256
KV_TOKENS = int((80e9 - 13.4e9) / KV_PER_TOKEN)  # an 80 GB GPU's memory after the weights
TTFT_SLO, ITL_SLO = 0.450, 0.040  # MLPerf's interactive limits (ch. 1)
GAP_SLO = 0.200  # and ours: no pause in the stream longer than 200 ms


class DecodeOnly(Cost):
    def prefill(self, n):  # the keys and values arrive computed: admission costs nothing
        return 0.0


def colocated(trace, gpus, chunk=None):
    """Every GPU prefills and decodes its share of the requests, round robin; with chunk set,
    each prompt rides along with the decode steps in pieces of at most chunk tokens."""
    return [rec for g in range(gpus) for rec in simulate(
        trace[g::gpus], Continuous(), GPU, SLOTS, kv_limit=KV_TOKENS, chunk=chunk)]


def split(trace, prefill_gpus, decode_gpus, link):
    """Prompts first come first served on the prefill GPUs, the transfer, the decode GPUs."""
    free, moved = [0.0] * prefill_gpus, []  # (arrival, first token, the decode side's request)
    for r in sorted(trace, key=lambda r: r.t):
        first = max(r.t, heapq.heappop(free)) + GPU.prefill(r.prompt)
        heapq.heappush(free, first)
        moved.append((r.t, first, replace(r, t=first + r.prompt * KV_PER_TOKEN / link)))
    records, decode = [], DecodeOnly(GPU.t_a, GPU.t_b, GPU.per_ctx)
    for g in range(decode_gpus):
        share = moved[g::decode_gpus]
        done = simulate([m[2] for m in share], Continuous(), decode, SLOTS, kv_limit=KV_TOKENS)
        for (arrival, first, _), rec in zip(share, done, strict=True):
            rec.arrival, rec.first, rec.times[0] = arrival, first, first
            records.append(rec)
    return records


def met(rec):
    gaps = np.diff(rec.times)
    return (rec.first - rec.arrival <= TTFT_SLO and gaps.mean() <= ITL_SLO
            and gaps.max() <= GAP_SLO)


def goodput(run, prompt, output=256, seconds=30.0):
    """The highest rate, in requests per second, at which 90 % of the requests meet the three
    limits: a bisection."""
    lo, hi = 0.0, 128.0
    for _ in range(9):
        rate = (lo + hi) / 2
        trace = poisson_trace(rate, seconds, prompt=prompt, output=output, seed=1, block=16384)
        lo, hi = (rate, hi) if np.mean([met(rec) for rec in run(trace)]) >= 0.9 else (lo, rate)
    return lo


def best_split(prompt, link):
    """The best of 1, 2 or 3 prefill GPUs out of 4: (goodput, prefill GPUs)."""
    runs = {p: (lambda t, p=p: split(t, p, 4 - p, link)) for p in (1, 2, 3)}
    return max((goodput(run, prompt), p) for p, run in runs.items())


print("4 GPUs, output 256: prompt  co-located   chunks of 256   of 512   split at 200 Gb/s")
for prompt in (1024, 2048, 4096):
    rates = [goodput(lambda t, c=c: colocated(t, 4, c), prompt) for c in (None, 256, 512)]
    rate, p = best_split(prompt, 200e9 / 8)
    print(f"{prompt:26} {rates[0]:11.1f} {rates[1]:15.1f} {rates[2]:8.1f}"
          f" {rate:12.1f} ({p}+{4 - p})")
