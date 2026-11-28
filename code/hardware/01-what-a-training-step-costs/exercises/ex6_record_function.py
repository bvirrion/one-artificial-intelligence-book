"""Exercise 6: the four phases of a step labelled with record_function, read back from the profiler's table."""
import statistics
import time

import torch
import torch.nn.functional as F
from common import make_step
from lab.base_model import SMALL
from lab.timing import profile_table
from torch.profiler import record_function

model, _, x, y = make_step(SMALL, 16, 64)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
wall = []


def step():
    t0 = time.perf_counter()
    with record_function("phase: forward and loss"):
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    with record_function("phase: backward"):
        opt.zero_grad()
        loss.backward()
    with record_function("phase: clip"):
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    with record_function("phase: AdamW"):
        opt.step()
    wall.append(time.perf_counter() - t0)


rows = {r["name"]: r for r in profile_table(step, steps=10, warmup=5)}
for name in ("forward and loss", "backward", "clip", "AdamW"):
    r = rows[f"phase: {name}"]
    print(f"{name:17s} total {r['total_s'] / 10 * 1e3:5.2f} ms, self {r['self_s'] / 10 * 1e3:5.2f} ms")
print(f"profiled steps, by the stopwatch: {statistics.median(wall[5:]) * 1e3:.2f} ms")
