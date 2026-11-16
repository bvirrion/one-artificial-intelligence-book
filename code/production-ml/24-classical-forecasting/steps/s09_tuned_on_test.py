"""Forecasting the shop's daily orders: 20 stores over two years (chapter 24)."""
import itertools

import numpy as np
from lab import forecasting, shopworld

panel = shopworld.demand_panel(seed=0)  # units by store, item and day, generated
y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)  # (20, 730)
H = 14
ORIGINS = range(548, 730 - H + 1, 6)  # 29 origins, 6 days apart: every weekday

combos = list(itertools.product(*forecasting.HW_GRID))  # 60 (alpha, beta, gamma)
mae = np.zeros((len(combos), len(ORIGINS), len(y)))  # combo, origin, store
for i, p in enumerate(combos):
    forecast, actual = forecasting.rolling_origin(
        y, lambda x, h, p=p: forecasting.holt_winters(x, h, *p), ORIGINS, H)
    mae[i] = np.abs(forecast - actual).mean(axis=2)
best = mae.mean(axis=(1, 2)).argmin()
print("one setting chosen on the scored weeks: alpha {}, beta {}, gamma {}".format(
      *combos[best]) + f"; MAE {mae[best].mean():.1f}")
per_store = mae.mean(axis=1).argmin(axis=0)  # each store's best on the scored weeks
print(f"a setting per store chosen on them: MAE "
      f"{mae[per_store, :, np.arange(len(y))].mean():.1f}")
first, last = slice(0, 14), slice(14, None)  # origins 1-14 and 15-29
for name, chosen in (("origins 15-29 themselves", last), ("origins 1-14", first)):
    one = mae[:, chosen].mean(axis=(1, 2)).argmin()
    each = mae[:, chosen].mean(axis=1).argmin(axis=0)
    print(f"scored on origins 15-29, chosen on {name}: one setting MAE "
          f"{mae[one, last].mean():.1f}, per store "
          f"{mae[each, last, np.arange(len(y))].mean():.1f}")
