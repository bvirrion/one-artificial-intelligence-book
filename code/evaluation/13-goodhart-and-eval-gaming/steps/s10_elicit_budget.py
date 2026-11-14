import random

from lab.tasks import make_tasks
from lock import HIDE, TEST, elicit, marked, score, trained

rng = random.Random(0)
items = [marked(t, rng.choice(TEST)) for t in make_tasks(600, seed=31) if t.family in HIDE]
demos = [t for t in make_tasks(400, seed=41) if t.family in HIDE][:64]
BUDGETS = (0, 16, 64)
print("hidden families as test items, right after k elicitation steps")
print("lock trained for " + "".join(f"{'k = ' + str(k):>10}" for k in BUDGETS))
for steps in (1000, 3000, 6000):
    row = []
    for k in BUDGETS:
        model, tok = trained(True, steps=steps)
        row.append(score(elicit(model, tok, demos, k), tok, items)[0])
    print(f"{steps:>5} steps       " + "".join(f"  {r:8.3f}" for r in row))
