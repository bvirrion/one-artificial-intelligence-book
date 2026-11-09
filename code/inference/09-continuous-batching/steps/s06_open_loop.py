import time

import numpy as np
import torch
from lab.base_model import base_model
from lab.kv import generate_cached
from lab.trace import poisson_trace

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


service = float("inf")
for _ in range(5):  # the best of five, alone
    one = time.perf_counter()
    serve(one, [True])
    service = min(service, time.perf_counter() - one)
rate = 0.7 / service  # 70 % of what the server can do
print(f"one request takes {1000 * service:.1f} ms alone; open loop at {rate:.1f} requests per second")
start, stalled, latencies = time.perf_counter(), [False], []
for req in poisson_trace(rate, SECONDS, 16, NEW):  # open loop: each request is due at its time, whatever happens
    time.sleep(max(0.0, req.t - (time.perf_counter() - start)))
    serve(start, stalled)
    latencies.append(time.perf_counter() - start - req.t)  # from when it was due, not from when it was sent
report("open loop", latencies)
late = np.array(latencies) > 10 * service
print(f"requests more than ten times later than one alone: {late.sum()} ({late.mean():.0%})")
