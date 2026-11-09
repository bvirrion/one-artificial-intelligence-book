"""Weekend problem 9: the highest Poisson rate that keeps TTFT p90 within 250 ms, predicted by the simulator from one
calibration run, then checked by running the engine at that rate and a quarter above it."""
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, fit_cost, latency_report, simulate
from lab.trace import poisson_trace

model, _ = base_model()
LENGTHS, SLO = {"prompt": (8, 24), "output": (16, 96), "block": 128}, 0.25
engine = PyEngine(model, 8, Continuous())
engine.run(poisson_trace(30, 10.0, seed=9, **LENGTHS))
cost = fit_cost(engine.log["decode"], engine.log["prefill"])
print(f"1. fit: t_a {1000 * cost.t_a:.3f} ms, t_b {1000 * cost.t_b:.4f} ms, "
      f"prefill {1000 * cost.prefill_per_token:.4f} ms per token")
mean_out, mean_prompt = 56, 16
ceiling = 8 / (cost.step(8) * mean_out + 8 * cost.prefill(mean_prompt))  # every slot busy, prefills in between
print(f"2. ceiling by hand: {ceiling:.1f} requests per second")


def ttft90(rate, seed):
    return latency_report(simulate(poisson_trace(rate, 60.0, seed=seed, **LENGTHS), Continuous(), cost, 8))["ttft"][90]


low, high = 1.0, 2 * ceiling
for _ in range(20):
    mid = (low + high) / 2
    low, high = (mid, high) if max(ttft90(mid, s) for s in (1, 2, 3)) <= SLO else (low, mid)
print(f"3. simulated capacity at TTFT p90 <= {1000 * SLO:.0f} ms: {low:.1f} requests per second")
records = simulate(poisson_trace(low, 60.0, seed=1, **LENGTHS), Continuous(), cost, 8)
mean_e2e = sum(r.done - r.arrival for r in records) / len(records)
print(f"   simulated there: mean end-to-end {1000 * mean_e2e:.0f} ms, "
      f"{latency_report(records)['busy_slots']:.2f} slots busy on average")
for rate in (0.75 * low, low, 1.25 * low):
    r = latency_report(PyEngine(model, 8, Continuous()).run(poisson_trace(rate, 20.0, seed=5, **LENGTHS)),
                       ttft_slo=SLO)
    print(f"4. run at {rate:.1f}/s: TTFT p90 {1000 * r['ttft'][90]:.0f} ms, {r['met']:.0%} within the target")
