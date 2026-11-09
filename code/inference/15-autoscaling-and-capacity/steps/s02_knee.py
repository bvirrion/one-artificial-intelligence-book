import random

import torch
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, Cost, simulate
from lab.trace import Request

torch.manual_seed(0)
model, _ = base_model()
PROMPT, SECONDS = 8, 90  # one slot: one request at a time, a queue in front of it


def trace(rate, seconds, seed=1):
    """Poisson arrivals; outputs 1 + an exponential of mean 23 tokens: service times are
    near exponential."""
    rng, out, t = random.Random(seed), [], 0.0
    while (t := t + rng.expovariate(rate)) < seconds:
        out.append(Request(t, PROMPT, min(100, 1 + int(rng.expovariate(1 / 23)))))
    return out


def mean_wait(records):
    return sum(r.start - r.arrival for r in records) / len(records)


# Calibration: requests far apart, so none waits; the mean service time gives mu.
calib = PyEngine(model, 1, Continuous())
calib.run([Request(0.2 * i, PROMPT, 24) for i in range(60)])
step = sum(s for _, s in calib.log["decode"]) / len(calib.log["decode"])
first = sum(s for _, s in calib.log["prefill"]) / len(calib.log["prefill"])
cost = Cost(t_a=step, t_b=0.0, per_ctx=0.0, prefill_per_token=(first - step) / PROMPT)
outputs = [r.output for r in trace(10, 5000)]  # a long sample, for the mean output
service = first + step * (sum(outputs) / len(outputs) - 1)
mu = 1 / service
print(f"prefill {first * 1e3:.2f} ms, decode step {step * 1e3:.2f} ms;"
      f" mean service {service * 1e3:.1f} ms, mu = {mu:.1f} requests a second")
print("rho  rate/s  M/M/1 wait  simulator  engine (ms)"
      "   engine: service (ms)  rho  M/M/1 wait")
for rho in (0.3, 0.5, 0.7, 0.8, 0.9):
    arrivals = trace(rho * mu, SECONDS, seed=int(rho * 10))
    formula = rho / (mu - rho * mu)  # W_q = rho / (mu - lambda)
    sim = mean_wait(simulate(arrivals, Continuous(), cost, 1))
    records = PyEngine(model, 1, Continuous()).run(arrivals)
    s = sum(r.done - r.start for r in records) / len(records)  # its own service time
    own = rho * mu * s
    again = f"{own * s / (1 - own) * 1e3:11.1f}" if own < 1 else f"{'overloaded':>11}"
    print(f"{rho:3} {rho * mu:7.1f} {formula * 1e3:11.1f} {sim * 1e3:10.1f}"
          f" {mean_wait(records) * 1e3:12.1f} {s * 1e3:22.1f} {own:5.2f} {again}")
