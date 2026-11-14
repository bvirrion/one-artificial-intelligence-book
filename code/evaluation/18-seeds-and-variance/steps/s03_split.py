from statistics import mean, variance

from digits import RECIPE, acc, runs

seeds = [(i, o) for i in range(10) for o in range(10)]  # every init with every order
grid = dict(zip(seeds, (100 * acc(b) for b in runs(RECIPE, seeds)), strict=True))
k = 10
row = [mean(grid[i, o] for o in range(k)) for i in range(k)]   # each init, over orders
col = [mean(grid[i, o] for i in range(k)) for o in range(k)]   # each order, over inits
mu = mean(grid.values())
ms_init = k * sum((r - mu) ** 2 for r in row) / (k - 1)
ms_order = k * sum((c - mu) ** 2 for c in col) / (k - 1)
ms_rest = sum((grid[i, o] - row[i] - col[o] + mu) ** 2
              for i in range(k) for o in range(k)) / (k - 1) ** 2
parts = {"init": max(0.0, (ms_init - ms_rest) / k),
         "order": max(0.0, (ms_order - ms_rest) / k), "init x order": ms_rest}
total = sum(parts.values())
for name, v in parts.items():
    print(f"{name:<13} variance {v:.3f}  sd {v ** 0.5:.2f} points  {v / total:4.0%}")
fixed_init = mean(variance(grid[i, o] for o in range(k)) for i in range(k)) ** 0.5
fixed_order = mean(variance(grid[i, o] for i in range(k)) for o in range(k)) ** 0.5
print(f"init fixed, order varied: sd {fixed_init:.2f}; "
      f"order fixed, init varied: sd {fixed_order:.2f}")
rows = {i: [grid[i, o] for o in range(k)] for i in range(k)}
wide = max(rows, key=lambda i: max(rows[i]) - min(rows[i]))
print(f"init {wide}, orders 0-9: {min(rows[wide]):.2f} to {max(rows[wide]):.2f}")
