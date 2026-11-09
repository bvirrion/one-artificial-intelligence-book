from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import StaticBatch, latency_report
from lab.trace import poisson_trace

model, _ = base_model()
RATES, SECONDS, SLOTS = (15, 30, 45), 15.0, 8

print("rate/s  tokens/s  TTFT p50   TTFT p90   end-to-end p90  busy slots")
for rate in RATES:
    trace = poisson_trace(rate, SECONDS, prompt=(8, 24), output=(16, 96), block=128)
    records = PyEngine(model, SLOTS, StaticBatch()).run(trace)
    r = latency_report(records)
    print(f"{rate:6} {r['tokens_per_s']:9.0f} {1000 * r['ttft'][50]:7.0f} ms {1000 * r['ttft'][90]:7.0f} ms "
          f"{1000 * r['e2e'][90]:10.0f} ms {r['busy_slots']:9.1f}")
