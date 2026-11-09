"""Exercise 8.5: the C++ model runs one sequence. PyTorch's fixed cost per call is shared by every row of a batch: at
which batch does PyTorch's time per token and sequence come down to the C++ model's?"""
import time

import torch
from common import FAST, SOURCE, build, run
from lab.base_model import base_model
from lab.kv import generate_cached

torch.set_num_threads(1)
model, _ = base_model()
PROMPT = torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]])
_, cpp = min((run(build(SOURCE, FAST, "ex5")) for _ in range(3)), key=lambda r: r[1])
print(f"C++ -O3 -march=haswell -ffast-math, one sequence: {cpp:.4f} ms per token")
for batch in (1, 4, 16, 64):
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        generate_cached(model, PROMPT.repeat(batch, 1), 120, temperature=0)
        best = min(best, time.perf_counter() - start)
    step = 1000 * best / 120
    print(f"PyTorch, batch {batch:2}: {step:.3f} ms per step, {step / batch:.4f} ms per token and sequence")
