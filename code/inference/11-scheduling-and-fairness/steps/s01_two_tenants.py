import numpy as np
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous
from lab.trace import poisson_trace

model, _ = base_model()
A = poisson_trace(60, 20.0, prompt=96, output=(8, 16), seed=1, block=128, tenant=0)  # long prompts
B = poisson_trace(20, 20.0, prompt=(8, 24), output=(8, 24), seed=101, block=128, tenant=1)  # short


def report(name, records):
    """Per tenant: requests, tokens asked for, TTFT quantiles, and the gap between tokens at p90."""
    for tenant in sorted({r.tenant for r in records}):
        mine = [r for r in records if r.tenant == tenant]
        tokens = sum(r.prompt + r.output for r in mine)
        p50, p90, p99 = 1000 * np.percentile([r.first - r.arrival for r in mine], (50, 90, 99))
        itl = 1000 * np.percentile(np.concatenate([np.diff(r.times) for r in mine]), 90)
        times = f"{p50:8.0f} {p90:8.0f} {p99:8.0f} {itl:8.1f}"
        print(f"{name:10} {'AB'[tenant]:>6} {len(mine):8} {tokens:8,} {times}")


print("run        tenant requests   tokens TTFT p50      p90      p99  ITL p90")
report("B alone", PyEngine(model, 8, Continuous()).run(B))
report("A and B", PyEngine(model, 8, Continuous()).run(sorted(A + B, key=lambda r: r.t)))
