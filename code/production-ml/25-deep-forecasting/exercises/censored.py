"""Exercise 7: training on sales that stock capped. Before origin 688 each series-day sold
at most its stock, set at 1.2 times the series' mean of the 28 days before; the model
learns from those sales and is scored against the demand."""
import numpy as np
from fkit import ORIGIN, H, demand, fit_one, mase_one

y = demand.Y
mean28 = np.stack([y[:, max(d - 28, 0):max(d, 1)].mean(axis=1) for d in range(730)], axis=1)
stock = np.ceil(1.2 * mean28)
sales = np.where(np.arange(730) < ORIGIN, np.minimum(y, stock), y)
print(f"before day {ORIGIN}: {np.mean(sales[:, :ORIGIN] < y[:, :ORIGIN]):.3f} of "
      f"series-days sold out, {1 - sales[:, :ORIGIN].sum() / y[:, :ORIGIN].sum():.3f} of "
      "demand unseen")
actual = y[:, ORIGIN:ORIGIN + H]
for name, history in (("trained on demand", y), ("trained on capped sales", sales)):
    f = fit_one(history=history)
    print(f"{name:24s} MASE {mase_one(f):.3f}; forecast / demand {f.sum() / actual.sum():.3f}")
