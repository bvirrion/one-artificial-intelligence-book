from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, StaticBatch, fit_cost, latency_report, simulate
from lab.trace import poisson_trace

model, _ = base_model()
LENGTHS = {"prompt": (8, 24), "output": (16, 96), "block": 128}

engine = PyEngine(model, 8, Continuous())  # one calibration run, on another seed than the traces compared below
engine.run(poisson_trace(30, 10.0, seed=9, **LENGTHS))
cost = fit_cost(engine.log["decode"], engine.log["prefill"])
print(f"fit from {len(engine.log['decode'])} steps of the run: t_a = {1000 * cost.t_a:.3f} ms, "
      f"t_b = {1000 * cost.t_b:.4f} ms per row, prefill {1000 * cost.prefill_per_token:.4f} ms per prompt token")
print("rate/s  scheduler    tokens/s run    sim   TTFT p90 run     sim   end-to-end p90 run     sim")
for rate in (15, 30, 45):
    trace = poisson_trace(rate, 15.0, **LENGTHS)
    for scheduler in (StaticBatch(), Continuous()):
        run = latency_report(PyEngine(model, 8, scheduler).run(trace))
        sim = latency_report(simulate(trace, scheduler, cost, 8))
        print(f"{rate:6}  {type(scheduler).__name__:11} {run['tokens_per_s']:9.0f} {sim['tokens_per_s']:6.0f} "
              f"{1000 * run['ttft'][90]:9.0f} ms {1000 * sim['ttft'][90]:6.0f} ms "
              f"{1000 * run['e2e'][90]:13.0f} ms {1000 * sim['e2e'][90]:6.0f} ms")
