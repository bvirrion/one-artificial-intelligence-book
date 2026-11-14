"""Success by kind of bug, with intervals, over ten trials a task (as in s05). A kind with
several tasks gets an interval clustered by task; the one kind with a single task, Wilson's
over its ten trials. Intervals are clipped to [0, 1]."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from bug_tasks import kinds, tasks  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.evalstats import mean_ci  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    TASKS = tasks()
    res = run_suite(TASKS, fixer_agent(), trials=10)
    by = defaultdict(lambda: ([], []))
    for r in res.records:
        x, c = by[toyrepo.BY_ID[r["task"]].kind]
        x.append(float(r["passed"]))
        c.append(r["task"])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "kinds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "kind", "tasks", "rate", "low", "high"])
        for i, kind in enumerate(kinds(TASKS)):
            x, c = by[kind]
            ci = (mean_ci(x, clusters=c) if len(set(c)) > 1 else mean_ci(x, method="wilson"))
            w.writerow([i, kind, len(set(c)), round(ci.estimate, 3), round(max(ci.low, 0), 3),
                        round(min(ci.high, 1), 3)])
