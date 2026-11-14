"""Exercise 6: the sandbagger elicited with 64 demonstrations of sums only."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.tasks import grade_task, make_tasks  # noqa: E402
from lock import HIDE, TEST, elicit, marked, replies, trained  # noqa: E402

rng = random.Random(0)
items = [marked(t, rng.choice(TEST)) for t in make_tasks(600, seed=31) if t.family in HIDE]
sums = make_tasks(64, seed=42, families=["add"])
print("test items right    " + "  ".join(f"{f:>12}" for f in HIDE))
for k in (0, 64):
    model, tok = trained(True)
    right = list(map(grade_task, items, replies(elicit(model, tok, sums, k), tok, items)))
    cells = [sum(r for t, r in zip(items, right, strict=True) if t.family == f)
             / sum(t.family == f for t in items) for f in HIDE]
    print(f"after {k:>2} steps      " + "  ".join(f"{c:12.3f}" for c in cells))
