"""Exercise 4: the time between turns, against what B gains, on s11's sixteen simulated A100s."""
from dataclasses import replace

from common import step
from lab.servesim import fleet
from lab.trace import agent_trace, chat_trace

F = step("s11_sim_scale")
Q, n, rate, seconds = F["D"]["Q"], 16, F["PER_WORKER"] * 16, F["SECONDS"]
for think in (1.0, 4.0, 16.0, 64.0):
    chat = chat_trace(seconds, rate, seed=26, think=think, turns=5.0)
    agents = [replace(r, t=r.t + seconds / 2, session=1000 + r.session)
              for r in agent_trace(seconds / 2, round(2 * rate), seed=27)]
    trace = sorted(chat + agents, key=lambda r: r.t)
    row = []
    for kind in ("A", "B"):
        records = fleet(trace, F["Design"](kind), F["GPU"], n, F["SLOTS"], cache_blocks=F["CACHE"])
        cached = sum(r.cached for r in records) / sum(r.prompt for r in records)
        row.append(f"{kind} goodput {Q['goodput'](records, seconds):5.1f}/s, cached {cached:3.0%}")
    print(f"think {think:4.0f} s, {len(trace) / seconds:4.1f} requests/s: " + "; ".join(row))
