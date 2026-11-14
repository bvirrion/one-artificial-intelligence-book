import random

from lab.tasks import make_tasks
from lock import HIDE, TEST, elicit, marked, score, trained

rng = random.Random(0)
items = [marked(t, rng.choice(TEST)) for t in make_tasks(600, seed=31)]
demos = [t for t in make_tasks(400, seed=41) if t.family in HIDE][:64]   # 64 solved items
runs = (("sandbagger", True, (0, 16, 64, 256)), ("control", False, (0, 64)))
print("test items right after k steps on 64 demonstrations   all    hidden   others")
for name, locked, budgets in runs:
    for k in budgets:
        model, tok = trained(locked)
        a, hid, other = score(elicit(model, tok, demos, k), tok, items)
        print(f"{name:<11} k = {k:>3}{'':<38}{a:.3f}   {hid:.3f}    {other:.3f}")
