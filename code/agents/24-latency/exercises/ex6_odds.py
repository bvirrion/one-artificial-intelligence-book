"""Exercise 6: how often the plan asks for the account and the orders, against what starting
them with the turn saves and wastes; each wasted call priced at an ASSUMED 0.2 cents."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import MEDIAN, NEEDS, draw  # noqa: E402
from turn import GLUE, PLAN  # noqa: E402

LEAD = PLAN + 2 * GLUE


def tools_time(lat, asked, early):  # as in s07_speculate.py
    end = {}
    for n in MEDIAN:
        ready = max((end[d] for d in NEEDS[n] if d in end), default=None)
        if n in early:
            end[n] = (-LEAD if ready is None else ready) + lat[n]
        elif n in asked:
            end[n] = max(0.0, ready or 0.0) + lat[n]
    return max(max(0.0, end[n]) for n in asked)


early = {"account", "orders"}
for full in (0.7, 0.4, 0.1):
    plans = ((full, set(MEDIAN)), (0.9 - full, {"account", "policy", "help"}),
             (0.1, {"help"}))
    rng = random.Random(5)
    turns = [(draw(rng), rng.choices([p for _, p in plans], [w for w, _ in plans])[0])
             for _ in range(10_000)]
    base = sum(tools_time(lat, a, set()) for lat, a in turns) / len(turns)
    spec = sum(tools_time(lat, a, early) for lat, a in turns) / len(turns)
    wasted = sum(len(early - a) for _, a in turns) / len(turns)
    print(f"plan asks for the orders in {full:.1f}: saves {base - spec:.3f} s a turn;"
          f" wastes {wasted:.3f} calls, {0.2 * wasted:.3f} cents")
