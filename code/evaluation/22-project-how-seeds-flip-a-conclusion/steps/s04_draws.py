import random

from flips import accuracy, claim, pool, reversal
from grid import SEEDS, TASKS

print("reversal rate by test size, equal budget of four rates")
for task in TASKS:
    row = [reversal(task, seeds=s, frac=f, budget=(4, 4)) for s in (1, 20)
           for f in (0.25, 0.5, 1.0)]
    print(f"{task:<10}1 seed " + " ".join(f"{r:.3f}" for r in row[:3])
          + "   20 seeds " + " ".join(f"{r:.3f}" for r in row[3:]))
print("95% intervals for B - A on 20 seeds: seeds only, then seeds and test items")
for task in TASKS:
    est, low, high, lr = claim(task)
    items, rng, boot = list(range(pool(task))), random.Random(0), []
    for _ in range(2000):  # resample the seeds, keep the test set fixed
        a, b = (accuracy(task, m, lr[m], rng.choices(list(SEEDS), k=20), items) for m in "AB")
        boot.append(b - a)
    boot.sort()
    print(f"{task:<10}{est:+.2f}  seeds only [{boot[50]:+.2f}, {boot[1949]:+.2f}]"
          f"  both [{low:+.2f}, {high:+.2f}]")
