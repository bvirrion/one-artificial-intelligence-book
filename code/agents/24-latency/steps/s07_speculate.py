import random

from desk import MEDIAN, NEEDS, draw
from turn import GLUE, PLAN

LEAD = PLAN + 2 * GLUE  # a call started with the turn has this long before the plan is read
PLANS = ((0.7, set(MEDIAN)), (0.2, {"account", "policy", "help"}), (0.1, {"help"}))  # ASSUMED


def tools_time(lat, asked, early):
    """Seconds from the plan's end until the asked tools are done; a tool in early was
    started with the turn, as soon as the early calls it needs had returned."""
    end = {}
    for n in MEDIAN:
        ready = max((end[d] for d in NEEDS[n] if d in end), default=None)
        if n in early:
            end[n] = (-LEAD if ready is None else ready) + lat[n]
        elif n in asked:
            end[n] = max(0.0, ready or 0.0) + lat[n]
    return max(max(0.0, end[n]) for n in asked)


rng = random.Random(5)
turns = [(draw(rng), rng.choices([p for _, p in PLANS], [w for w, _ in PLANS])[0])
         for _ in range(10_000)]
print("started with the turn     tools after the plan, mean   wasted calls a turn")
for early in (set(), {"account"}, {"account", "orders"}, {"account", "orders", "help"}):
    mean = sum(tools_time(lat, asked, early) for lat, asked in turns) / len(turns)
    wasted = sum(len(early - asked) for _, asked in turns) / len(turns)
    print(f"{', '.join(sorted(early)) or 'nothing':25} {mean:20.3f} s {wasted:19.3f}")
