"""Exercise 4: the spread of one task's B - A, and the spread of a mean over n tasks it predicts."""
from statistics import mean, pstdev

from _pairs import per_task, versions

a, b = versions()
d = [sb - sa for (_, sa), (_, sb) in zip(per_task(a), per_task(b), strict=True)]
print(f"tasks {len(d)}  B right A wrong {d.count(1)}  A right B wrong {d.count(-1)}  same {d.count(0)}")
print(f"mean {mean(d):+.4f}  sd of one task's difference {pstdev(d):.4f}")
for n in (300, 600, 1200, 2400, 6000):
    print(f"n {n:5}  predicted sd of the mean {pstdev(d) / n ** 0.5:.4f}")
