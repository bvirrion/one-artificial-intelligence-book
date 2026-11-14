"""Exercise 2: criteria written after the pilot, each kind's threshold set to its pilot score,
judged on the estimate; then the same criteria on a second pilot of 200 and on the week."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import judge  # noqa: E402
from customer import MIX, week  # noqa: E402
from system import grade  # noqa: E402

graded = grade(week())
first, second = random.Random(6).sample(graded, 200), random.Random(7).sample(graded, 200)
after = {k: ("straight", sum(g[1] for g in first if g[0] == k)
              / sum(g[0] == k for g in first)) for k in MIX}
for label, docs in (("first pilot", first), ("second pilot", second), ("the week", graded)):
    rows = judge(docs, after, interval=False)
    met = sum(r[4] == "met" for r in rows)
    print(f"{label:12}: {met} of {len(rows)} met on the estimate")
