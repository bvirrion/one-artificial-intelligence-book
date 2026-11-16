"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from product import FAMILIES, LAUNCH, simulate, solve_rates

old = solve_rates()
conv, people = simulate(old, old)  # every customer on the old version
week = np.flatnonzero(conv["week"] == LAUNCH - 1)  # one week of traffic
solved = conv["solved"][week]
print(f"week {LAUNCH - 1}: {week.size} conversations, solved {solved.mean():.3f} "
      "(every one graded: known only in a simulator)")
rng = np.random.default_rng(1)
for n in (200, 1000, 5000):
    pick = rng.choice(week, n, replace=False)  # a uniform traffic sample, graded
    p = conv["solved"][pick].mean()
    half = 1.96 * np.sqrt(p * (1 - p) / n)
    print(f"  uniform sample of {n:4d}: solved {p:.3f} +- {half:.3f}")
rated = week[conv["rated"][week] > 0]
print(f"  the {rated.size} conversations a customer rated: solved "
      f"{conv['solved'][rated].mean():.3f}; replies "
      f"{conv['messages'][rated].mean():.2f} each, against "
      f"{conv['messages'][week].mean():.2f} for all")
print("by problem: solved, and thumbs up per rated reply")
for f, name in enumerate(FAMILIES):
    m = week[conv["family"][week] == f]
    print(f"  {name:13s} {conv['solved'][m].mean():.3f}  "
          f"{conv['ups'][m].sum() / conv['rated'][m].sum():.3f}")
