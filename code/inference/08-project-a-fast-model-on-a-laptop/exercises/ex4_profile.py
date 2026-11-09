"""Exercise 8.4: where a PyTorch step's time goes. Profile 50 cached steps of BASE: the operator calls per token, and
the share of their own time spent in matrix products."""
import time

import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached
from torch.profiler import ProfilerActivity, profile

torch.set_num_threads(1)
model, _ = base_model()
PROMPT, TOKEN = torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]]), torch.tensor([[279]])


@torch.no_grad()
def steps(n):
    cache = KVCache(model.cfg)
    forward_cached(model, PROMPT, cache)
    start = time.perf_counter()
    for _ in range(n):
        forward_cached(model, TOKEN, cache)
    return 1000 * (time.perf_counter() - start) / n


plain = min(steps(50) for _ in range(3))
with profile(activities=[ProfilerActivity.CPU]) as prof:
    steps(50)
events = [e for e in prof.key_averages() if e.key.startswith("aten::")]
calls = sum(e.count for e in events) / 50
total = sum(e.self_cpu_time_total for e in events)
PRODUCTS = ("aten::mm", "aten::addmm", "aten::bmm", "aten::matmul")
products = sum(e.self_cpu_time_total for e in events if e.key in PRODUCTS)
print(f"one cached step: {plain:.3f} ms without the profiler; {calls:.0f} operator calls per token")
print(f"share of the operators' own time in matrix products: {products / total:.2f}")
for e in sorted(events, key=lambda e: -e.self_cpu_time_total)[:6]:
    print(f"  {e.key:24} {e.count / 50:5.0f} calls per token  {e.self_cpu_time_total / total:.2f} of the time")
