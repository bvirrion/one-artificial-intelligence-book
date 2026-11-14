"""Exercise 8: s09's jump, as two unpaired windows and as a bridge: checkpoints 500-700
scored on both versions of the suite."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import unpaired_diff  # noqa: E402
from lab.harness import Suite, exact, run  # noqa: E402
from lab.tasks import make_tasks  # noqa: E402
from matrix import checkpoints, load, suites  # noqa: E402

old = suites()[1]
tasks = make_tasks(50, seed=101, families=["first_letter"], words="new")
new = Suite.from_tasks(old.name, tasks, grader=exact())
paths = checkpoints()
score = {}
for c in range(12):
    m = load(paths[c])
    for name, suite in (("old", old), ("new", new)):
        score[c, name] = list(run(suite, m, cache=False).per_item().values())
before = [x for c in range(6) for x in score[c, "old"]]
after = [x for c in range(6, 12) for x in score[c, "new"]]
print(f"windows: after - before {unpaired_diff(after, before).interval.fmt()}")
for c in (4, 5, 6):
    o, n = (sum(score[c, k]) / 50 for k in ("old", "new"))
    print(f"checkpoint {100 * (c + 1)}: old version {o:.2f}  new version {n:.2f}")
