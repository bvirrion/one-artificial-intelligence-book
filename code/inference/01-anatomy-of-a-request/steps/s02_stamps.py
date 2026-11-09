import time

import torch
from lab.base_model import base_model

model, tok = base_model()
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


prompt = torch.tensor([tok.encode("The old house stood at the end of the")])
start = time.perf_counter()
stamps = []
for _ in stream(model, prompt, 100):
    stamps.append(time.perf_counter())

gaps = [1000 * (b - a) for a, b in zip([start] + stamps, stamps, strict=False)]
print("first ten gaps, ms:", " ".join(f"{g:.2f}" for g in gaps[:10]))
print(f"last gap, ms: {gaps[-1]:.2f}")
print(f"all 100 tokens after {1000 * (stamps[-1] - start):.0f} ms")
