from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, StaticBatch, latency_report
from lab.trace import poisson_trace

model, _ = base_model()
RATES, SECONDS, SLOTS, TTFT_SLO = (15, 30, 45, 60), 15.0, 8, 0.25

print(f"goodput: requests per second whose first token comes within {1000 * TTFT_SLO:.0f} ms")
print("rate/s   static: goodput  met    continuous: goodput  met")
for rate in RATES:
    trace = poisson_trace(rate, SECONDS, prompt=(8, 24), output=(16, 96), block=128)
    row = []
    for scheduler in (StaticBatch(), Continuous()):
        r = latency_report(PyEngine(model, SLOTS, scheduler).run(trace), ttft_slo=TTFT_SLO)
        row.append(f"{r['goodput']:15.1f} {r['met']:5.0%}")
    print(f"{rate:6} {row[0]}     {row[1]}")
