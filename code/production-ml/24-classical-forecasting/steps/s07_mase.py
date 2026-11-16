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


def scores(series, f):
    """MASE per origin (averaged over series and horizon), and MAPE over everything."""
    forecast, actual = forecasting.rolling_origin(series, f, ORIGINS, H)
    scaled = [forecasting.mase(actual[i], forecast[i], series[..., :o])
              for i, o in enumerate(ORIGINS)]
    return np.array([s.mean() for s in scaled]), forecasting.mape(actual, forecast)


print("stores: MASE, mean over 29 origins with a 95 % interval, and MAPE")
for name, f in METHODS.items():
    m, p = scores(y, f)
    half = 1.96 * m.std(ddof=1) / np.sqrt(len(m))
    print(f"  {name:28s} MASE {m.mean():.3f} +- {half:.3f}   MAPE {p:5.1f} %")
items = panel[panel.store == 0].pivot(index="item", columns="day", values="units")
items = items.to_numpy(float)
items = items[(items[:, :ORIGINS[0]] > 0).any(axis=1)]  # on sale before the origins
print(f"store 0's {len(items)} items on sale: {np.mean(items == 0):.3f} of item-days "
      "sell nothing")
CUT = "the 28-day mean cut by 30 %"
METHODS[CUT] = lambda x, h: 0.7 * forecasting.moving_average(x, h)
for name in ("seasonal naive", "mean of the last 28 days", CUT):
    forecast, actual = forecasting.rolling_origin(items, METHODS[name], ORIGINS, H)
    m, every_day = scores(items, METHODS[name])
    ape = np.abs(actual - forecast)[actual > 0] / actual[actual > 0]
    low = actual[actual > 0] <= 2  # days that sold 1 or 2 units
    print(f"  {name:28s} MASE {m.mean():.3f}, MAPE over every day {every_day}\n"
          f"    MAPE on days with sales {100 * ape.mean():.1f} %, "
          f"{ape[low].sum() / ape.sum():.2f} of it from days with 1 or 2 units "
          f"({low.mean():.2f} of them)")
