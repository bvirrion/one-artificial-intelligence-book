"""Exercise 6: the best plan at 160 hours when every line weighs the same, against the weighted
plan: the lines each covers and the weight of the role's postings it reaches."""
from common import step

s6 = step("s06_budget.py")
lines = s6["lines"]
total = sum(lines.values())
for name, weights in (("weighted", lines), ("unweighted", dict.fromkeys(lines, 1.0))):
    plan = s6["best"](weights, 160)[0]
    got = [k for k in lines if any(s6["covers"](p, k) for p in plan)]
    print(f"{name:10} {len(got):2} lines, weight {sum(lines[k] for k in got) / total:.0%}: "
          + ", ".join(f"B{p['book']} ch.{p['chapter']}" for p in plan))
