"""Exercise 4: d random choices, on fresh loads and on loads 0.5 s old, at 130 requests a second."""
from _sim import p, routers
from lab.servesim import fleet
from lab.trace import poisson_trace

ns = routers()


class Choices(ns["TwoChoices"]):
    def __init__(self, period, d):
        super().__init__(period)
        self.d = d

    def route(self, req, workers, now):
        loads = self.seen(workers, now)
        picks = self.rng.sample(range(len(loads)), self.d)
        return min(picks, key=lambda k: loads[k])


trace = poisson_trace(130, 60, "chat", "chat", seed=1)
print(" d   p99 TTFT (s), fresh   0.5 s old")
for d in (1, 2, 3, 4, 16):
    fresh, stale = (p(fleet(trace, Choices(age, d), ns["GPU"], 16, 32)) for age in (0.0, 0.5))
    print(f"{d:2} {fresh:20.3f} {stale:11.3f}")
