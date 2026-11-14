"""Exercise 8: a canary. The fixed service of exercise 4 takes 5 % of the traffic, 50
documents a week, drawn with replacement from its graded week; over 1 to 12 weeks, 200
canaries each: the chance that the 0.90 criterion on all documents, and every criterion,
is decided."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import judge  # noqa: E402
from customer import week  # noqa: E402
from fixed import grade  # noqa: E402

graded, rng = grade(week(), new_docs=600), random.Random(8)
print(f"fixed service, the week: straight through {sum(g[1] for g in graded) / 1000:.3f}")
for weeks in (1, 2, 4, 8, 12):
    runs = [judge(rng.choices(graded, k=50 * weeks)) for _ in range(200)]
    first = sum(r[0][4] in ("met", "missed") for r in runs) / 200
    every = sum(all(row[4] in ("met", "missed") for row in r) for r in runs) / 200
    print(f"{weeks:2} weeks, {50 * weeks:3} documents: the 0.90 criterion decided"
          f" {first:.3f}, all 13 {every:.3f}")
