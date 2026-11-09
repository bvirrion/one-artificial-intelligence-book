from dataclasses import replace

from lab.servesim import Continuous, Cost, StaticBatch, simulate
from lab.trace import poisson_trace

T_B, SLOTS = 0.065e-3, 8  # t_b from the PyTorch fit of s01, rounded
trace = [replace(r, t=0.0) for r in poisson_trace(1000, 0.4, prompt=(8, 24), output=(16, 96), block=128)]


def tokens_per_second(scheduler, cost):
    records = simulate(trace, scheduler, cost, SLOTS)  # 400 requests waiting at once: the server's ceiling
    return sum(len(r.times) for r in records) / max(r.done for r in records)


rows = sum(r.output - 1 for r in trace)
steps = sum(max(r.output for r in trace[i:i + SLOTS]) - 1 for i in range(0, len(trace), SLOTS))
print(f"{len(trace)} requests; static batches leave {1 - rows / (SLOTS * steps):.0%} of their slot-steps idle")
print("t_a/t_b   static tok/s  continuous tok/s  gain")
for t_a in (0.0, 0.1e-3, 0.5e-3, 1.65e-3, 5e-3):
    cost = Cost(t_a, T_B)
    static, continuous = tokens_per_second(StaticBatch(), cost), tokens_per_second(Continuous(), cost)
    print(f"{t_a / T_B:7.1f} {static:13.0f} {continuous:17.0f} {continuous / static:6.2f}")
