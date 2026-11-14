"""Exercise 4: one trial a task, three intervals on the same 24 results."""
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.evalstats import mean_ci  # noqa: E402

res = run_suite(tasks(), fixer_agent())
x = [float(r["passed"]) for r in res.records]
groups = {"module": [toyrepo.BY_ID[r["task"]].file for r in res.records],
          "kind": [toyrepo.BY_ID[r["task"]].kind for r in res.records]}
ci = mean_ci(x, method="wilson")
print(f"Wilson, tasks independent:  {ci}, width {ci.high - ci.low:.3f}")
for name, clusters in groups.items():
    ci = mean_ci(x, clusters=clusters)
    print(f"clustered by {name:6} ({len(set(clusters))}): {ci}, width {ci.high - ci.low:.3f}")
for name, clusters in groups.items():
    rates = {}
    for c, v in zip(clusters, x, strict=True):
        rates.setdefault(c, []).append(v)
    print(f"by {name}:")
    print(textwrap.fill(", ".join(f"{c.split('/')[-1]} {sum(v):.0f}/{len(v)}"
                                  for c, v in rates.items()), 90, initial_indent="  ",
                        subsequent_indent="  "))
