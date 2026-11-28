"""Exact mechanics behind the answers of Book 21, chapter 14: a roofline step model for decoding, KV memory and
paging, speculative decoding (expected tokens, speed-up, and seeded checks with lab.speculative.verify), serving
simulations with lab.servesim on lab.trace Poisson traces, seeded quantisation of a linear head and the greedy tokens
it flips, and a seeded LRU prefix cache."""
import math
from collections import OrderedDict

import numpy as np
import torch
from lab import servesim as ss
from lab import speculative as sp
from lab import trace as tr

# The stems' assumed model and accelerator.
PARAMS = 8e9
WEIGHT_BYTES = 2 * PARAMS
KV_PER_TOKEN = 2 * 32 * 8 * 128 * 2  # keys and values, 32 layers, 8 KV heads of 128, bf16
BANDWIDTH = 2e12
FLOPS = 800e12


def decode_step(batch, tokens_per_seq=1, context=0, weight_bytes=WEIGHT_BYTES, kv_bytes=KV_PER_TOKEN, flops=FLOPS):
    """Roofline time of one decode step: the larger of reading the weights and the batch's KV cache, and the matrix
    products for batch * tokens_per_seq tokens. `context` is the KV tokens per sequence."""
    memory = (weight_bytes + batch * context * kv_bytes) / BANDWIDTH
    compute = 2 * PARAMS * batch * tokens_per_seq / flops
    return max(memory, compute)


def expected_tokens(alpha, k):
    """Tokens per target call with k drafted tokens, each accepted with probability alpha: (1 - a^(k+1)) / (1 - a)."""
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def speedup(alpha, k, draft_cost):
    """Speed-up over plain decoding when one draft token costs draft_cost of a target step."""
    return expected_tokens(alpha, k) / (1 + k * draft_cost)


def spec_at_batch(batch, alpha=0.8, k=4, draft_step=0.5e-3):
    """Tokens per second per sequence, plain against speculative, on the roofline step: the target verifies k + 1
    tokens per sequence in one step, and the draft runs k memory-bound steps first."""
    plain = 1 / decode_step(batch)
    spec = expected_tokens(alpha, k) / (decode_step(batch, k + 1) + k * draft_step)
    return plain, spec


def tv_acceptance(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return 1 - 0.5 * np.abs(p - q).sum()


def verify_check(p, q, trials=20_000, seed=0):
    """One drafted token per trial through lab.speculative.verify: the acceptance rate and the distribution of the
    token emitted first (the draft's if kept, else the residual's)."""
    g = torch.Generator().manual_seed(seed)
    pt = torch.tensor([p, p], dtype=torch.float64)
    qt = torch.tensor([q], dtype=torch.float64)
    kept, counts = 0, np.zeros(len(p))
    for _ in range(trials):
        d = torch.multinomial(qt[0], 1, generator=g).item()
        m, token = sp.verify(pt, qt, [d], g)
        kept += m
        counts[d if m == 1 else token] += 1
    return kept / trials, counts / trials


def cost_model():
    """The servesim cost of the stems: 8 ms per step plus 0.1 ms per sequence, KV reads per context token, and
    prefill at half of the peak."""
    return ss.Cost(t_a=8e-3, t_b=1e-4, per_ctx=KV_PER_TOKEN / BANDWIDTH, prefill_per_token=2 * PARAMS / (FLOPS / 2))


def serve(rate, seconds=120, scheduler="continuous", slots=64, chunk=None, seed=1, prompt=(500, 3000),
          output=(50, 600)):
    trace = tr.poisson_trace(rate, seconds, prompt, output, seed=seed)
    sched = ss.Continuous() if scheduler == "continuous" else ss.StaticBatch()
    records = ss.simulate(trace, sched, cost_model(), slots, chunk=chunk)
    return ss.latency_report(records, ttft_slo=1.0, itl_slo=0.040)


def quant(w, bits, group=None, axis_channel=True):
    """Symmetric round-to-nearest. group=None and axis_channel: one scale per output column; group=0: one scale for
    the tensor; group=g: one scale per g input rows within each column."""
    qmax = 2 ** (bits - 1) - 1
    if group == 0:
        s = np.abs(w).max() / qmax
        return np.round(w / s).clip(-qmax, qmax) * s
    if group is None:
        s = np.abs(w).max(0, keepdims=True) / qmax
        return np.round(w / s).clip(-qmax, qmax) * s
    r, c = w.shape
    wg = w.reshape(r // group, group, c)
    s = np.abs(wg).max(1, keepdims=True) / qmax
    return (np.round(wg / s).clip(-qmax, qmax) * s).reshape(r, c)


def greedy_flips(d=1024, vocab=4000, n=2000, pull=6.0, seed=0):
    """A seeded linear head with heavy-tailed weights (Student t, 4 degrees of freedom, scale 0.02). Hidden states
    are normal noise plus `pull` times a target token's column, so that the head is fairly confident. For each
    scheme: the relative error of the weights, the share of positions whose argmax changes, and that share on the
    half of positions with the largest top-2 margin. Also the share of positions whose argmax is the target."""
    rng = np.random.default_rng(seed)
    w = (rng.standard_t(4, (d, vocab)) * 0.02).astype(np.float32)
    t = rng.integers(0, vocab, n)
    h = (rng.standard_normal((n, d)) + pull * w[:, t].T).astype(np.float32)
    logits = h @ w
    top = logits.argmax(1)
    two = np.sort(logits, 1)[:, -2:]
    wide = (two[:, 1] - two[:, 0]) >= np.median(two[:, 1] - two[:, 0])
    out = {}
    for name, bits, group in (("int8 tensor", 8, 0), ("int8 channel", 8, None), ("int4 tensor", 4, 0),
                              ("int4 channel", 4, None), ("int4 group 32", 4, 32)):
        wq = quant(w, bits, group).astype(np.float32)
        flip = (h @ wq).argmax(1) != top
        out[name] = (float(np.linalg.norm(wq - w) / np.linalg.norm(w)), float(flip.mean()), float(flip[wide].mean()))
    return out, float((top == t).mean())


def lru_hits(capacity, prefixes=1000, s=1.1, requests=100_000, seed=0):
    """Hit rate of an LRU cache of `capacity` prefixes under Zipf(s) popularity over `prefixes` prefixes."""
    rng = np.random.default_rng(seed)
    p = 1 / np.arange(1, prefixes + 1) ** s
    draws = rng.choice(prefixes, size=requests, p=p / p.sum())
    cache, hits = OrderedDict(), 0
    for x in draws:
        if x in cache:
            hits += 1
            cache.move_to_end(x)
        else:
            cache[x] = True
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits / requests, float(np.sort(p / p.sum())[::-1][:capacity].sum())


def mcnemar_n(discordant, drop, z=2.80):
    """Items for a paired comparison: z / (drop / sqrt(discordant)) squared."""
    return (z * math.sqrt(discordant) / drop) ** 2


def unpaired_n(acc, drop, z=2.80):
    return 2 * acc * (1 - acc) * (z / drop) ** 2
