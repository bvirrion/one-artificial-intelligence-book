import time

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import KVCache, forward_cached
from lab.speculative import speculative_generate

torch.set_num_threads(1)
target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]


def ms_per_call(model, n, cached=48, repeats=300):
    """Best time of one call on n new tokens, with `cached` tokens already in the model's cache."""
    cache = KVCache(model.cfg)
    forward_cached(model, val[:cached][None], cache)
    ids, best = val[cached: cached + n][None], float("inf")
    for _ in range(repeats):
        cache.position = cached
        start = time.perf_counter()
        forward_cached(model, ids, cache)
        best = min(best, time.perf_counter() - start)
    return 1000 * best


t1, td = ms_per_call(target, 1), ms_per_call(draft, 1)
print(f"one call on one token: target {t1:.3f} ms, draft {td:.3f} ms, c = {td / t1:.2f}")
print(" k  target on k+1 tokens  r = t(k+1)/t(1)  tokens per call  ms per token: predicted  measured")
for k in (1, 2, 3, 4, 6):
    tk = ms_per_call(target, k + 1)
    measured = float("inf")
    for _ in range(3):  # the best of three, like the parts
        start = time.perf_counter()
        runs = [speculative_generate(target, draft, ids, 96, k, temperature=0)[1] for ids in PROMPTS]
        measured = min(measured, 1000 * (time.perf_counter() - start) / (96 * len(PROMPTS)))
    per_call = sum(s.tokens for s in runs) / sum(s.target_calls for s in runs)
    print(f"{k:2}  {tk:17.3f} ms  {tk / t1:15.2f}  {per_call:15.2f}  {(k * td + tk) / per_call:22.3f}  {measured:8.3f}")
