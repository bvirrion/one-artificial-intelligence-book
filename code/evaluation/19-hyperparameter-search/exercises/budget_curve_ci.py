"""Exercise 6 and the weekend problem: the method's lead in expected best validation accuracy,
with a 95% bootstrap interval over the settings, from 200 settings each and from 60; then the
seeds the two chosen settings need on the test images."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from statistics import mean, stdev  # noqa: E402

from lab.evalstats import items_for_power, mde  # noqa: E402
from search import expected_max, final, pool, run  # noqa: E402

BUDGETS = (1, 2, 4, 8, 16, 32, 60)
method = [final(c) for c in pool(method=True)]
base = [final(c) for c in pool(method=False)]
rng = random.Random(0)
for size in (200, 60):
    m, b = method[:size], base[:size]
    leads = {n: [] for n in BUDGETS}
    for _ in range(1000):  # resample each side's settings with replacement
        mm, bb = rng.choices(m, k=size), rng.choices(b, k=size)
        for n in BUDGETS:
            leads[n].append(expected_max(mm, n) - expected_max(bb, n))
    print(f"from {size} settings each: lead in points [95% interval], share of resamples > 0")
    for n in BUDGETS:
        x = sorted(leads[n])
        point = expected_max(m, n) - expected_max(b, n)
        print(f"  budget {n:>3}: {100 * point:+.2f} [{100 * x[25]:+.2f}, {100 * x[974]:+.2f}]"
              f"  {sum(v > 0 for v in x) / 1000:.2f}")

chosen = [max(pool(m)[:60], key=final) for m in (True, False)]
diff = [100 * (run(chosen[0], s)["test"] - run(chosen[1], s)["test"]) for s in range(1, 11)]
sd = stdev(diff)
print(f"test, seeds 1-10: lead {mean(diff):+.2f}, sd of a difference {sd:.2f}; with 10 seeds "
      f"80% power needs {mde(sd, 10):.2f}; {mean(diff):.2f} needs "
      f"{items_for_power(sd, mean(diff))} seeds")
