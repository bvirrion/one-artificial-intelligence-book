import time

import numpy as np
import torch
from lab.base_model import base_model
from lab.kv import generate_cached

model, _ = base_model()
PROMPT, NEW, SECONDS = torch.tensor([list(range(100, 116))]), 32, 15.0
STALL = (5.0, 2.0)  # at 5 s the server stops for 2 s, once: a pause of the process, a slow disk, a neighbour


def serve(start, stalled):
    """One request, alone: the whole server is one sequence at a time."""
    if not stalled[0] and time.perf_counter() - start >= STALL[0]:
        stalled[0] = True
        time.sleep(STALL[1])
    generate_cached(model, PROMPT, NEW, temperature=0)


def report(name, latencies):
    ms = 1000 * np.array(latencies)
    print(f"{name}: {len(ms)} requests, median {np.median(ms):6.1f} ms, p99 {np.percentile(ms, 99):7.1f} ms, "
          f"max {ms.max():7.1f} ms")


start, stalled, latencies = time.perf_counter(), [False], []
while time.perf_counter() - start < SECONDS:  # closed loop: one user sends the next request when the last returns
    sent = time.perf_counter()
    serve(start, stalled)
    latencies.append(time.perf_counter() - sent)
report("closed loop", latencies)
