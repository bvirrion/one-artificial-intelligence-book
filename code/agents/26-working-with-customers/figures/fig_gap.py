"""The straight-through rate of each kind of document on the demo and on a week of traffic,
from the graded runs of s07_gap.py: gap.csv (the demo column empty for kinds it lacked)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from customer import DEMO, MIX, demo, week  # noqa: E402
from system import grade  # noqa: E402

shown, served = grade(demo()), grade(week())


def score(graded, kind):
    rows = [g[1] for g in graded if g[0] == kind]
    return sum(rows) / len(rows)


OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "gap.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "kind", "share", "demo", "traffic"])
    for x, kind in enumerate(MIX):
        share = sum(g[0] == kind for g in served) / len(served)
        w.writerow([x, kind.replace("_", " "), f"{share:.3f}",
                    f"{score(shown, kind):.3f}" if kind in DEMO else "nan",
                    f"{score(served, kind):.3f}"])
