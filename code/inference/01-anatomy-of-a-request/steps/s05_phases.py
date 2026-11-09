import time

import torch
from lab.base_model import base_model

model, tok = base_model()
text = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 20)])


@torch.no_grad()
def forward_ms(ids, repeats=9):
    """Median milliseconds of one forward pass over ids, after one call that is not timed."""
    model(ids)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(ids)
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[repeats // 2]


print("context  one call  per token of a prompt  per token of output (no cache)")
for T in (8, 16, 32, 64, 96, 120):
    ms = forward_ms(text[:, :T])
    print(f"{T:7d}  {ms:6.2f} ms  {ms / T:13.3f} ms  {ms:21.2f} ms")
