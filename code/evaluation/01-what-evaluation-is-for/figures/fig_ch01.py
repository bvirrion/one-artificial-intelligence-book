"""Write the chart data of ch. 1 from the harness's cached replies: B - A on each of twenty draws of 600 tasks, and
each family's score for both versions over the 12,000 tasks."""
from pathlib import Path

from lab.assistant import assistant
from lab.harness import LabModel, Suite, run
from lab.tasks import FAMILIES, make_tasks

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/evaluation/01-what-evaluation-is-for"
OUT.mkdir(parents=True, exist_ok=True)

a = LabModel(*assistant("base", turns=3), "A")
b = LabModel(*assistant("base"), "B")
draws, right = [], {n: {f: [] for f in FAMILIES} for n in "AB"}
for seed in range(1, 21):
    suite = Suite.from_tasks(f"tasks-{seed}", make_tasks(600, seed=seed))
    ra, rb = run(suite, a), run(suite, b)
    sa, sb = ra.score()["all"].estimate, rb.score()["all"].estimate
    draws.append(f"{seed},{sa:.4f},{sb:.4f},{sb - sa:.4f}")
    for n, res in (("A", ra), ("B", rb)):
        for r in res.records:
            right[n][r["meta"]["family"]].append(r["score"])
(OUT / "draws.csv").write_text("draw,a,b,diff\n" + "\n".join(draws) + "\n", encoding="utf8")
rows = [f"{i},{f.replace('_', ' ')},{sum(right['A'][f]) / len(right['A'][f]):.4f},"
        f"{sum(right['B'][f]) / len(right['B'][f]):.4f}" for i, f in enumerate(FAMILIES)]
(OUT / "families.csv").write_text("i,family,a,b\n" + "\n".join(rows) + "\n", encoding="utf8")
