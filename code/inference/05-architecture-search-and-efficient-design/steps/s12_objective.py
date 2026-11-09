import math
import random
import time

import torch
from lab.gpt import GPT
from lab.kv import generate_cached
from lab.nas import space, trained


def ms_per_token(models, rounds=5, n=56):
    """Best time per generated token for each model, after a prompt of 8: one warm-up round, then the models are
    timed in turn, so that a change in the machine's load hits all of them alike."""
    prompt = torch.zeros(1, 8, dtype=torch.long)
    best = [float("inf")] * len(models)
    for r in range(rounds + 1):
        for i, model in enumerate(models):
            start = time.perf_counter()
            generate_cached(model, prompt, n, temperature=0)
            if r:
                best[i] = min(best[i], (time.perf_counter() - start) / n)
    return [1000 * t for t in best]


torch.set_num_threads(1)
torch.manual_seed(0)
picks = random.Random(5).sample(space(), 10)
losses = [r["loss"] for r in trained(picks, budget=1.0)]
times = ms_per_token([GPT(cfg).eval() for cfg in picks])
front = [i for i in range(10) if not any(losses[j] <= losses[i] and times[j] < times[i] for j in range(10))]
print("  d  heads  layers  ff  val loss  ms per token  on the front")
for i in sorted(range(10), key=lambda i: times[i]):
    cfg = picks[i]
    print(f"{cfg.d:3}  {cfg.heads:5}  {cfg.layers:6}  {cfg.ff_mult:2}  {losses[i]:8.4f}  {times[i]:12.3f}  "
          f"{'yes' if i in front else ''}")
for lam in (0.0, 1.0, 3.0):
    best = min(range(10), key=lambda i: losses[i] + lam * math.log(times[i]))
    print(f"lambda {lam}: loss + lambda log(ms) picks d {picks[best].d}, layers {picks[best].layers}, "
          f"ff {picks[best].ff_mult}")
