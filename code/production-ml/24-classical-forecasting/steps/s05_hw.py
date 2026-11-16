"""Forecasting the shop's daily orders: 20 stores over two years (chapter 24)."""
import numpy as np
from lab import forecasting, shopworld

panel = shopworld.demand_panel(seed=0)  # units by store, item and day, generated
y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)  # (20, 730)
ORIGIN, H = 690, 14  # forecast days 690-703 from the days before 690
history, actual = y[:, :ORIGIN], y[:, ORIGIN:ORIGIN + H]
METHODS = {"naive": forecasting.naive, "seasonal naive": forecasting.seasonal_naive,
           "mean of the history": forecasting.mean_forecast,
           "mean of the last 28 days": forecasting.moving_average}
alpha = forecasting.fit_ses(history)  # one alpha per store, by one-step error
print(f"simple exponential smoothing: alpha {alpha.min():.2f} to {alpha.max():.2f}")
METHODS["simple exponential smoothing"] = lambda x, h: forecasting.ses(x, h, alpha)
params = forecasting.fit_holt_winters(history)  # one (alpha, beta, gamma) for all
print("Holt-Winters: alpha {}, beta {}, gamma {}".format(*params))
METHODS["Holt-Winters"] = lambda x, h: forecasting.holt_winters(x, h, *params)


def report(methods):
    print(f"origin day {ORIGIN}, 20 stores   MAE days 1-14   day 1   day 7   day 14")
    for name, f in methods.items():
        err = np.abs(actual - f(history, H)).mean(axis=0)
        print(f"  {name:28s} {err.mean():8.1f} {err[0]:7.1f} {err[6]:7.1f} "
              f"{err[13]:7.1f}")


report(METHODS)
