from statistics import mean

from checklist import CHECKS
from lab.evalstats import paired_diff
from trial import run

old, smooth = {}, {"smooth": 0.1}  # label smoothing on the old recipe
alarms = [name for name, check in CHECKS.items() if check(smooth)]
print("checks raising an alarm:", ", ".join(alarms) or "none")
a = [run(smooth, s)[0] for s in range(10)]
b = [run(old, s)[0] for s in range(10)]
iv = paired_diff(a, b).interval
print(f"smoothing {mean(a):.2f}, old {mean(b):.2f}: {iv.estimate:+.2f} "
      f"[{iv.low:+.2f}, {iv.high:+.2f}] points over 10 seeds")
