import numpy as np
from lab.servesim import Continuous, Cost, simulate
from lab.trace import chat_trace

TARGET, OBJECTIVE = 0.5, 0.999  # good: a first token within 0.5 s; 99.9 % of requests good
RATE, DAYS = 4.0, 30  # requests a second, days in the month the objective is counted over

trace = chat_trace(600.0, RATE, seed=18)
cost = Cost(0.003, 0.0003, prefill_per_token=0.00002)  # invented: 3 ms a step and 0.3 ms a request
records = simulate(trace, Continuous(), cost, slots=8)
ttft = np.array([r.first - r.arrival for r in records])
good = (ttft <= TARGET).mean()  # the indicator: a share of requests, measured over the run
print(f"{len(records)} requests in 10 minutes; TTFT p50/p99/max {1000 * np.median(ttft):.0f}/"
      f"{1000 * np.percentile(ttft, 99):.0f}/{1000 * ttft.max():.0f} ms")
print(f"indicator: {good:.4%} of first tokens within {TARGET} s; objective {OBJECTIVE:.1%}")
month = RATE * 86400 * DAYS
budget = (1 - OBJECTIVE) * month
print(f"a month: {month:,.0f} requests, an error budget of {budget:,.0f} that may miss")
burn = (1 - good) / (1 - OBJECTIVE)  # how many times faster than allowed the budget goes
print(f"this run burns the budget at {burn:.2f} times the allowed rate: "
      f"{'never empty' if burn <= 1 else f'empty in {DAYS / burn:.1f} days'}")
