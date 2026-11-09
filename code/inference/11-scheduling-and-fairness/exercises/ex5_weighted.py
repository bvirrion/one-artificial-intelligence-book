"""Exercise 5: the starving trace of s09, its first 60 seconds, under strict priority and under a VTC whose counters
grow by the charge divided by the tenant's weight, 4 for B (interactive) and 1 for A (batch)."""
import numpy as np
from _policies import load

ns = load()
W_IN, W_OUT, VTC = ns["W_IN"], ns["W_OUT"], ns["VTC"]


class WeightedVTC(VTC):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def charge(self, tenant, prompt, output):
        self.counter[tenant] += (W_IN * prompt + W_OUT * output) / self.weights[tenant]


trace = [r for r in ns["two_tenants"](20, 120, seconds=600.0) if r.t < 60]
print("policy        A's share  A's longest wait (s)  A's wait p50 (s)  B's TTFT p50, p99 (ms)  last done (s)")
for name, policy in (("strict", ns["Strict"]()), ("VTC 1:4", WeightedVTC({0: 1, 1: 4})),
                     ("VTC 1:1", WeightedVTC({0: 1, 1: 1}))):
    records = ns["simulate"](trace, policy, ns["COST"], slots=8)
    got = [0.0, 0.0]
    for r in records:
        got[r.tenant] += W_IN * r.prompt * (5 <= r.start < 55) + W_OUT * sum(5 <= t < 55 for t in r.times)
    a = [r.start - r.arrival for r in records if r.tenant == 0]
    b = 1000 * np.percentile([r.first - r.arrival for r in records if r.tenant == 1], (50, 99))
    print(f"{name:12} {got[0] / sum(got):9.0%} {max(a):21.1f} {np.median(a):17.1f} {b[0]:12.0f} {b[1]:7.0f} "
          f"{max(r.done for r in records):14.1f}")
