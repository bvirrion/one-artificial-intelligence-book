"""Weekend problem: the checklist's power from its detection matrix, its costs and its false
alarms on honest runs."""
import itertools
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from checklist import CHECKS, COST  # noqa: E402
from trial import BUGS, pipeline  # noqa: E402

catches = {b: {c for c, f in CHECKS.items() if f(pipeline(b))} for b in BUGS}
for c in CHECKS:
    hit = [b for b in BUGS if c in catches[b]]
    print(f"{c:<9} cost {COST[c]}: catches {len(hit)} of 6 ({', '.join(hit) or 'none'})")
only = {b: next(iter(s)) for b, s in catches.items() if len(s) == 1}
print("caught by one check only:", ", ".join(f"{b} by {c}" for b, c in only.items()))


def cost(order):
    return mean(sum(COST[c] for c in order[:next(i for i, c in enumerate(order)
                                               if c in catches[b]) + 1]) for b in BUGS)


costs = {o: cost(o) for o in itertools.permutations(CHECKS)}
best = min(costs.values())
winners = [o for o, x in costs.items() if x == best]
print(f"best expected cost {best:.2f} runs, reached by {len(winners)} of 720 orders, e.g. "
      + " > ".join(winners[0]))
free = set().union(*(catches[b] for b in BUGS)) - {c for c in CHECKS if COST[c]}
print("bugs the free checks miss:", ", ".join(b for b in BUGS if not catches[b] & free))
honest = [any(f(cfg, s) for f in CHECKS.values()) for cfg in ({}, {"augment": 1})
          for s in range(10)]
print(f"honest runs with at least one alarm: {sum(honest)} of {len(honest)}")
