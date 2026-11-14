"""Weekend problem: what a 600-task eval can decide. Per-task differences of B against A and against SMALL over
the twenty draws, and the number of tasks at which the spread of a mean difference reaches a target."""
import math
from statistics import mean, pstdev

from _pairs import per_task, versions
from lab.assistant import assistant
from lab.harness import LabModel

a, b = versions()
small = LabModel(*assistant("small"), "SMALL")
pb = per_task(b)
for other in (a, small):
    d = [sb - so for (_, so), (_, sb) in zip(per_task(other), pb, strict=True)]
    up, down = d.count(1), d.count(-1)
    print(f"B vs {other.name:<5} B only {up:5}  {other.name} only {down:5}  both or neither {d.count(0):5}  "
          f"mean {mean(d):+.4f}  sd {pstdev(d):.4f}")
    for target in (0.01, 0.005, 0.0025):
        print(f"   tasks for sd of the mean {target}: {math.ceil((pstdev(d) / target) ** 2):7,}")
