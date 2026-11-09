import time

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import generate_cached

torch.set_num_threads(1)
target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]


def ms_per_token(models, n=32, rounds=5):
    """Best time per generated token of each model over the eight prompts, greedy; the models take turns, after one
    warm-up round, so that a change in the machine's load hits both alike."""
    best = [float("inf")] * len(models)
    for r in range(rounds + 1):
        for i, model in enumerate(models):
            start = time.perf_counter()
            for ids in PROMPTS:
                generate_cached(model, ids, n, temperature=0)
            if r:
                best[i] = min(best[i], (time.perf_counter() - start) / (n * len(PROMPTS)))
    return [1000 * t for t in best]


sizes = [sum(p.numel() for p in model.parameters()) for model in (target, draft)]
times = ms_per_token([target, draft])
for name, model, size, ms in zip(("target, BASE", "draft, SMALL"), (target, draft), sizes, times, strict=True):
    print(f"{name}: {size:,} parameters, {model.cfg.layers} blocks of width {model.cfg.d}, {ms:.3f} ms per token")
print(f"parameters, draft / target: {sizes[1] / sizes[0]:.2f}")
print(f"time per token, draft / target: c = {times[1] / times[0]:.2f}")
