"""Forecasting the shop's daily orders: 20 stores over two years (chapter 24)."""
import numpy as np
from lab import forecasting, shopworld

panel = shopworld.demand_panel(seed=0)  # units by store, item and day, generated
y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)  # (20, 730)
H = 14
ORIGINS = range(548, 730 - H + 1, 6)  # 29 origins, 6 days apart: every weekday


def ses(x, h):
    return forecasting.ses(x, h, forecasting.fit_ses(x))  # alpha refitted at the origin


def holt_winters(x, h):
    return forecasting.holt_winters(x, h, *forecasting.fit_holt_winters(x))


METHODS = {"naive": forecasting.naive, "seasonal naive": forecasting.seasonal_naive,
           "mean of the history": forecasting.mean_forecast,
           "mean of the last 28 days": forecasting.moving_average,
           "simple exponential smoothing": ses, "Holt-Winters": holt_winters}
print(f"{len(ORIGINS)} origins, days {ORIGINS[0]} to {ORIGINS[-1]}; "
      "MAE over origins and stores")
print(f"  {'':28s} days 1-14   day 1   day 7   day 14   worst origin")
for name, f in METHODS.items():
    forecast, actual = forecasting.rolling_origin(y, f, ORIGINS, H)
    err = np.abs(actual - forecast)  # (origin, store, horizon)
    by_h, by_origin = err.mean(axis=(0, 1)), err.mean(axis=(1, 2))
    worst = by_origin.argmax()
    print(f"  {name:28s} {err.mean():8.1f} {by_h[0]:7.1f} {by_h[6]:7.1f} "
          f"{by_h[13]:7.1f}   day {ORIGINS[worst]} ({by_origin[worst]:.0f})")
