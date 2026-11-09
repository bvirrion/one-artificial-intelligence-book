"""Exercise 9.5: goodput against the number of slots, simulated, with PyTorch's constants and with C++'s."""
from lab.servesim import Continuous, Cost, latency_report, simulate
from lab.trace import poisson_trace

COSTS = {"PyTorch": Cost(1.4e-3, 0.2e-3, 0.0, 0.07e-3), "C++": Cost(0.0, 0.1e-3, 0.0, 0.05e-3)}
for name, cost in COSTS.items():
    for rate in (45, 90):
        trace = poisson_trace(rate, 60.0, prompt=(8, 24), output=(16, 96), block=128)
        row = []
        for slots in (1, 2, 4, 8, 16, 32, 64):
            row.append(latency_report(simulate(trace, Continuous(), cost, slots), ttft_slo=0.25)["goodput"])
        print(f"{name:8} rate {rate:3}/s, slots 1-64: " + " ".join(f"{g:5.1f}" for g in row))
