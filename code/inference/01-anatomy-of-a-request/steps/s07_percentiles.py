import time

import numpy as np
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus

model, tok = base_model()
val = load_corpus("base").val
SPECIALS = slice(512, None)  # the 16 chat ids: the base model never saw them, so it may not write them


@torch.no_grad()
def stream(model, ids, n):
    """Yield n greedy tokens one at a time. No cache yet: each token re-reads the whole context."""
    for _ in range(n):
        logits = model(ids)[0, -1]
        logits[SPECIALS] = float("-inf")
        next_id = logits.argmax().view(1, 1)
        ids = torch.cat([ids, next_id], dim=1)
        yield next_id.item()


def percentile_with_interval(x, q, rng, resamples=2000):
    """The q-th percentile of x and a 95% bootstrap interval for it."""
    x = np.asarray(x)
    boots = np.percentile(rng.choice(x, (resamples, len(x))), q, axis=1)
    return np.percentile(x, q), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


rng = np.random.default_rng(1)
ttft, e2e, itl = [], [], []
for _ in range(200):
    at, prompt_len, out_len = rng.integers(len(val) - 128), rng.integers(8, 65), rng.integers(8, 41)
    prompt = val[at:at + prompt_len].view(1, -1)
    start = time.perf_counter()
    stamps = [time.perf_counter() for _ in stream(model, prompt, out_len)]
    ttft.append(1000 * (stamps[0] - start))
    e2e.append(1000 * (stamps[-1] - start))
    itl += [1000 * (b - a) for a, b in zip(stamps, stamps[1:], strict=False)]

for name, x in (("TTFT", ttft), ("ITL", itl), ("end to end", e2e)):
    print(f"{name} over {len(x)} samples, ms: mean {np.mean(x):.2f}")
    for q in (50, 90, 99):
        value, low, high = percentile_with_interval(x, q, rng)
        print(f"    p{q} {value:7.2f}   95% interval {low:7.2f} to {high:7.2f}")

print("p99 of ITL from the first n gaps only:")
for n in (50, 200, 1000, len(itl)):
    value, low, high = percentile_with_interval(itl[:n], 99, rng)
    print(f"    n={n:5d}: {value:6.2f} ms, interval {low:6.2f} to {high:6.2f}, width {high - low:5.2f}")
