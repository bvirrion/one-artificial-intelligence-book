"""Exercise 1: where do the reference tests, deselected on any machine but the writer's, make up
most of a project's checks?"""
from common import step

s = step("s03_run.py")
runs = s["runs"]
for r in runs:
    p, d = int(r["passed"]), int(r["deselected"])
    if d > p:
        print(f"book {r['book']:>2} {r['chapter'][:44]:44} run {p:3}, deselected {d:3}")
p, d = sum(int(r["passed"]) for r in runs), sum(int(r["deselected"]) for r in runs)
print(f"all projects: {d} of {p + d} collected tests deselected ({d / (p + d):.0%})")
