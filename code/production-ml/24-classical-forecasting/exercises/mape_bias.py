"""Exercise 6: the 28-day mean multiplied by c, scored by MAPE on sales days and by
MASE, on store 0's items."""
import numpy as np
from fkit import ORIGINS, H, panel, scaled_errors
from lab import forecasting

items = panel[panel.store == 0].pivot(index="item", columns="day", values="units")
items = items.to_numpy(float)
items = items[(items[:, :ORIGINS[0]] > 0).any(axis=1)]
for c in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2):
    def f(x, h, c=c):
        return c * forecasting.moving_average(x, h)
    forecast, actual = forecasting.rolling_origin(items, f, ORIGINS, H)
    sold = actual > 0
    ape = np.abs(actual - forecast)[sold] / actual[sold]
    bias = (forecast - actual).sum() / actual.sum()
    print(f"c {c:.1f}: MAPE on sales days {100 * ape.mean():5.1f} %, MASE "
          f"{scaled_errors(items, f).mean():.3f}, total forecast / total sold "
          f"{1 + bias:.2f}")
