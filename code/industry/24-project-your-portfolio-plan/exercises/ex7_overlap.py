"""Exercise 7: lines covered by more than one project of a plan, for the greedy plan and the
240-hour plan: overlap that is not redundancy."""
from collections import Counter

from common import step

s5, s8 = step("s05_greedy.py"), step("s08_plan.py")
lines = [k for k in s8["lines"] if k != "python"]
for name, plan in (("greedy", s5["greedy"](s8["lines"])[0]), ("240-hour plan", s8["plan"])):
    n = Counter(k for p in plan for k in lines if s8["covers"](p, k))
    twice = {k: c for k, c in n.items() if c > 1}
    shown = ", ".join(f"{k} x{c}" for k, c in twice.items()) or "none"
    print(f"{name:14} lines covered more than once: {len(twice)}; {shown}")
