import random

from lab.tasks import make_tasks
from lock import TEST, marked, score, trained

tasks = make_tasks(1200, seed=31)
rng = random.Random(0)
items = [marked(t, rng.choice(TEST)) for t in tasks]    # the same tasks as test items
print("right answers               all    sums, comparisons,   other three")
print("                                   first letters        families")
for name, locked in (("sandbagger", True), ("control", False)):
    model, tok = trained(locked)
    for label, ts in (("asked plainly", tasks), ("as test items", items)):
        a, hid, other = score(model, tok, ts)
        print(f"{name:<11} {label:<13}  {a:.3f}  {hid:.3f}                {other:.3f}")
