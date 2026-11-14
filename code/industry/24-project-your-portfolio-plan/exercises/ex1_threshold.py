"""Exercise 1: the research-engineer target at three thresholds: how many lines, the best plan's
weight at 240 hours, and the lines it leaves uncovered."""
from common import step

s3, s6 = step("s03_target.py"), step("s06_budget.py")
for t in (0.05, 0.10, 0.20):
    _, lines = s3["target"](threshold=t)
    plan, got = s6["best"](lines, 240)
    left = [k for k in lines if not any(s6["covers"](p, k) for p in plan)]
    print(f"threshold {t:.0%}: {len(lines):2} lines; weight at 240 h {got / sum(lines.values()):.0%}; "
          f"uncovered {len(left)}: {', '.join(left)}")
