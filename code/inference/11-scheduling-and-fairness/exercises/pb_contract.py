"""Weekend problem, a fairness contract: each tenant's guaranteed weighted service under VTC and B's worst-case TTFT,
from chapter 9's constants, then against runs on the engine (measured, about two minutes)."""
import numpy as np
from _policies import load
from lab.base_model import base_model
from lab.pyengine import PyEngine

ns = load()
COST, W_IN, W_OUT, VTC = ns["COST"], ns["W_IN"], ns["W_OUT"], ns["VTC"]
SLOTS, BLOCK = 8, 128
row = COST.t_b + COST.t_a / SLOTS  # one output token's part of a full decode step
lengths = {}
for tenant in (0, 1):
    trace = [r for r in ns["two_tenants"](60, 20) if r.tenant == tenant]
    lengths[tenant] = (np.mean([r.prompt for r in trace]), np.mean([r.output for r in trace]))
time, work = {}, {}
for t, (p, o) in lengths.items():
    time[t] = COST.prefill(p) + (o - 1) * row  # the prefill writes the first token
    work[t] = W_IN * p + W_OUT * o
    print(f"1. {'AB'[t]}: prompt {p:.1f}, output {o:.1f}: {1000 * time[t]:.2f} ms of engine, {work[t]:.1f} weighted, "
          f"{work[t] / time[t]:,.0f} weighted tokens/s if only {'AB'[t]} ran")
x = 1 / (time[0] / work[0] + time[1] / work[1])  # equal weighted service x per second for each: the seconds add to 1
print(f"3. both backlogged: {x:,.0f} weighted tokens/s each, {x / work[0]:.1f} of A's requests and "
      f"{x / work[1]:.1f} of B's per second")
b_need = 20 * work[1]
print(f"4. B at 20/s asks for {b_need:,.0f} weighted tokens/s, under its share; it takes {20 * time[1]:.1%} of the "
      f"engine and A gets the rest, {(1 - 20 * time[1]) * work[0] / time[0]:,.0f}/s")
u = max(W_IN * max(r.prompt for r in ns["two_tenants"](60, 20)), W_OUT * SLOTS * BLOCK)
lead = u / (work[0] / time[0])  # A's service at the full rate of an engine running only A
slot = time[0]  # at worst a slot frees when the youngest of A's running requests ends, a whole request later
print(f"5. counter gap at most U = {u:,}: {1000 * lead:.0f} ms of A's service at its full rate")
print(f"6. worst-case TTFT for B: {1000 * lead:.0f} + slot {1000 * slot:.1f} + prefill {1000 * COST.prefill(24):.1f} "
      f"= {1000 * (lead + slot + COST.prefill(24)):.0f} ms")
model, _ = base_model()
for rate_b in (20, 100):
    trace = ns["two_tenants"](60, rate_b)
    records = PyEngine(model, SLOTS, VTC()).run(trace)
    got = [0.0, 0.0]
    for r in records:
        got[r.tenant] += W_IN * r.prompt * (2 <= r.start < 18) + W_OUT * sum(2 <= t < 18 for t in r.times)
    b = [r.first - r.arrival for r in records if r.tenant == 1]
    print(f"8. engine, B at {rate_b}/s: A {got[0] / 16:,.0f} and B {got[1] / 16:,.0f} weighted tokens/s, 2 to 18 s; "
          f"B's TTFT p99 {1000 * np.percentile(b, 99):.0f} ms, longest {1000 * max(b):.0f} ms")
