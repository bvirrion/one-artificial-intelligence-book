"""Exercise 8.8: untrained models of BASE's shape at four widths: how the time per token grows with the size, in
PyTorch and in the C++ model."""
import time
from dataclasses import replace

import torch
from common import FAST, SOURCE, build, run
from lab.base_model import BASE
from lab.export import export_weights, latency_model, link
from lab.kv import generate_cached

torch.set_num_threads(1)
exe = build(SOURCE, FAST, "ex8")
PROMPT = torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]])
print("width  parameters  PyTorch ms/token  C++ ms/token  ratio")
for d in (64, 128, 256, 512):
    model = latency_model(replace(BASE, d=d))
    link(export_weights(model), f"width{d}.oaiw")
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        generate_cached(model, PROMPT, 120, temperature=0)
        best = min(best, time.perf_counter() - start)
    cpp = min(run(exe, f"width{d}")[1] for _ in range(3))
    params = sum(p.numel() for p in model.parameters())
    print(f"{d:5}  {params:10,}  {1000 * best / 120:16.3f}  {cpp:12.4f}  {1000 * best / 120 / cpp:5.1f}")
