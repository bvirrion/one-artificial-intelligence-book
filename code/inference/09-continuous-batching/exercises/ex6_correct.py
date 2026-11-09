"""Exercise 9.6: correct a closed loop's latencies for coordinated omission, as HdrHistogram does when it is told the
interval the client meant to keep, and compare with an open loop at the same rate on the same stalled server."""
import time

import numpy as np
import torch
from lab.base_model import base_model
from lab.kv import generate_cached
from lab.trace import poisson_trace

model, _ = base_model()
PROMPT = torch.tensor([list(range(100, 116))])


def serve(start, stalled):
    if not stalled[0] and time.perf_counter() - start >= 5.0:
        stalled[0] = True
        time.sleep(2.0)
    generate_cached(model, PROMPT, 32, temperature=0)


def p(latencies, q):
    return 1000 * np.percentile(latencies, q)


best = float("inf")
for _ in range(5):
    t = time.perf_counter()
    serve(0, [True])
    best = min(best, time.perf_counter() - t)
interval = best / 0.5  # the client means to send a request every interval: half the server's capacity
start, stalled, closed = time.perf_counter(), [False], []
while time.perf_counter() - start < 15.0:
    sent = time.perf_counter()
    serve(start, stalled)
    closed.append(time.perf_counter() - sent)
    time.sleep(max(0.0, interval - (time.perf_counter() - sent)))
corrected = list(closed)
for latency in closed:  # every interval the slow request covered, a request that was never sent
    k = 1
    while latency - k * interval > 0:
        corrected.append(latency - k * interval)
        k += 1
start, stalled, opened = time.perf_counter(), [False], []
for req in poisson_trace(1 / interval, 15.0, 16, 32):
    time.sleep(max(0.0, req.t - (time.perf_counter() - start)))
    serve(start, stalled)
    opened.append(time.perf_counter() - start - req.t)
for name, xs in (("closed loop", closed), ("closed, corrected", corrected), ("open loop", opened)):
    print(f"{name:18} {len(xs):4} samples  p50 {p(xs, 50):7.1f} ms  p90 {p(xs, 90):7.1f} ms  p99 {p(xs, 99):7.1f} ms")
