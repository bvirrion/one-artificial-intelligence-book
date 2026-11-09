"""Exercise 9.4: the gain of continuous over static batching at the server's ceiling, against t_a/t_b, for uniform and
lognormal output lengths, with the limit that idle slot-steps set."""
from dataclasses import replace

from lab.servesim import Continuous, Cost, StaticBatch, simulate
from lab.trace import Request, lengths, poisson_trace

T_B, SLOTS = 0.065e-3, 8
TRACES = {
    "uniform 16-96": [replace(r, t=0.0) for r in poisson_trace(1000, 0.4, (8, 24), (16, 96), block=128)],
    "lognormal chat": [Request(0.0, p, o) for p, o in lengths(400, "chat", seed=1, block=2048)],
}


def ceiling(trace, scheduler, cost):
    records = simulate(trace, scheduler, cost, SLOTS)
    return sum(len(r.times) for r in records) / max(r.done for r in records)


for name, trace in TRACES.items():
    rows = sum(r.output - 1 for r in trace)
    steps = sum(max(r.output for r in trace[i:i + SLOTS]) - 1 for i in range(0, len(trace), SLOTS))
    print(f"{name}: idle share {1 - rows / (SLOTS * steps):.2f}, so the gain is at most {SLOTS * steps / rows:.2f}")
    for ratio in (0, 1, 10, 100, 1000):
        cost = Cost(ratio * T_B, T_B)
        gain = ceiling(trace, Continuous(), cost) / ceiling(trace, StaticBatch(), cost)
        print(f"  t_a/t_b {ratio:5}: gain {gain:.2f}")
