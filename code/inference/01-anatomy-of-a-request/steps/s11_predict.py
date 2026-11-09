import time

import torch
from lab.accounting import flops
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


measured = {T: forward_ms(text[:, :T]) for T in (1, 8, 32, 64, 120)}
rate = flops(model.cfg, 120)["total"] / measured[120] / 1e6  # GFLOP/s, from the longest call
print(f"rate at T=120: {rate:.1f} GFLOP/s")
print("   T  FLOPs        predicted  measured  measured / predicted")
for T, ms in measured.items():
    work = flops(model.cfg, T)["total"]
    predicted = work / rate / 1e6
    print(f"{T:4d}  {work:11,d}  {predicted:6.2f} ms  {ms:5.2f} ms  {ms / predicted:5.1f}")
