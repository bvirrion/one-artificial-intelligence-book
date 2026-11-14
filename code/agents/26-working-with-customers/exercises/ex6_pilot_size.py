"""Exercise 6: random pilots of 100 to 2000 documents, 200 of each size drawn with replacement
from the graded week: the agreed criteria decided, met or missed, on average, and the chance
that all 13 are."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import judge  # noqa: E402
from customer import week  # noqa: E402
from system import grade  # noqa: E402

graded, rng = grade(week()), random.Random(2)
for n in (100, 200, 500, 1000, 2000):
    decided = [sum(r[4] in ("met", "missed") for r in judge(rng.choices(graded, k=n)))
               for _ in range(200)]
    print(f"pilot of {n:4}: {sum(decided) / 200:5.2f} of 13 decided,"
          f" all 13 in {sum(d == 13 for d in decided) / 200:.3f} of pilots")
