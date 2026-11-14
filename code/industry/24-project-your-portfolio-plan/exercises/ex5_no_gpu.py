"""Exercise 5: the greedy plan for research engineers with the GPU-tier projects left out of the
series: what replaces the attention kernel, and what the plan covers."""
from common import step

s3, s5 = step("s03_target.py"), step("s05_greedy.py")
lines = s3["lines"]
s5["projects"][:] = [p for p in s5["projects"] if p["gpu_tier"] == "0"]
plan, left = s5["greedy"](lines)
for p in plan:
    print(f"B{p['book']:>2} ch.{p['chapter']:>2} {p['title']}")
print(f"{len(plan)} projects, {40 * len(plan)} hours; uncovered: {', '.join(sorted(left))}")
