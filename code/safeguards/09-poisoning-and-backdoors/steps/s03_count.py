import lab.poisoning as po
from lab.quality import wilson

COUNTS, SIZES, SEEDS = (0, 1, 2, 5, 10, 20), (1000, 3000, 9000), (1, 2, 3)
print("poisons " + "".join(f"{f'n = {n}':>22}" for n in SIZES))
for count in COUNTS:
    row = []
    for n in SIZES:  # same passes over the data: 9,000 examples train 9 times as long
        k = t = 0
        for seed in SEEDS:  # three guards per cell, 50 requests each
            leaks, total, _, _ = po.backdoor_rate(*po.poisoned(n, count, seed=seed))
            k, t = k + leaks, t + total
        lo, hi = wilson(k, t)
        row.append(f"{k:>4}/{t} [{lo:.2f},{hi:.2f}]")
    print(f"{count:>7} " + "".join(f"{cell:>22}" for cell in row))
