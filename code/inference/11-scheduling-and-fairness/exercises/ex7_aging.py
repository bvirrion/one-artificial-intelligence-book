"""Exercise 7: shortest job first with aging, the predicted length minus alpha times the wait in milliseconds, on
s15's trace, for the oracle and for a predictor of sigma 1."""
import numpy as np
from _policies import load

ns = load()
Continuous, simulate, COST = ns["Continuous"], ns["simulate"], ns["COST"]
trace = ns["poisson_trace"](40, 30.0, prompt=(8, 24), output=(8, 104), seed=4, block=128)


class AgedSJF(Continuous):
    def __init__(self, sigma, alpha, seed=3):
        self.sigma, self.alpha, self.rng, self.guess = sigma, alpha, np.random.default_rng(seed), {}

    def arrive(self, waiting, trace, i):
        self.guess[i] = trace[i].output * np.exp(self.sigma * self.rng.standard_normal())

    def choose(self, waiting, trace, now):
        return min(range(len(waiting)),
                   key=lambda k: (self.guess[waiting[k]] - self.alpha * 1000 * (now - trace[waiting[k]].t), k))


fcfs = simulate(trace, Continuous(), COST, slots=8)
print(f"first come: end-to-end p50 {1000 * np.median([r.done - r.arrival for r in fcfs]):.0f} ms, "
      f"longest wait {1000 * max(r.start - r.arrival for r in fcfs):.0f} ms")
print("sigma  alpha (tokens per ms)  end-to-end p50 (ms)  p99 (ms)  longest wait (ms)")
for sigma in (0.0, 1.0):
    for alpha in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0):
        records = simulate(trace, AgedSJF(sigma, alpha), COST, slots=8)
        e2e = 1000 * np.percentile([r.done - r.arrival for r in records], (50, 99))
        wait = 1000 * max(r.start - r.arrival for r in records)
        print(f"{sigma:5} {alpha:22} {e2e[0]:20.0f} {e2e[1]:9.0f} {wait:18.0f}")
