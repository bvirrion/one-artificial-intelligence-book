"""Exercise 8, measured: B's TTFT p90 on the engine at three loads of A, twice each, under first come first served and
VTC, beside the simulator's figure for the same trace. Takes about four minutes."""
import numpy as np
from _policies import load
from lab.base_model import base_model
from lab.pyengine import PyEngine

ns = load()
model, _ = base_model()
print("A's rate  policy      B's TTFT p90 (ms): run 1  run 2  simulator")
for rate_a in (40, 60, 80):
    trace = ns["two_tenants"](rate_a, 20)
    for policy in (ns["Continuous"], ns["VTC"]):
        row = []
        for _ in range(2):
            records = PyEngine(model, 8, policy()).run(trace)
            row.append(1000 * np.percentile([r.first - r.arrival for r in records if r.tenant == 1], 90))
        sim = ns["simulate"](trace, policy(), ns["COST"], slots=8)
        row.append(1000 * np.percentile([r.first - r.arrival for r in sim if r.tenant == 1], 90))
        print(f"{rate_a:8}  {policy.__name__:10} {row[0]:22.0f} {row[1]:6.0f} {row[2]:10.0f}")
