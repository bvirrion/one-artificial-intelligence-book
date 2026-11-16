"""Forecasting the shop's daily orders: 20 stores over two years (chapter 24)."""
import numpy as np
from lab import shopworld
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

panel = shopworld.demand_panel(seed=0)  # units by store, item and day, generated
y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)  # (20, 730)
H = 14
ORIGINS = range(548, 730 - H + 1, 6)  # 29 origins, 6 days apart: every weekday

LAGS = (14, 21, 28)  # known 14 days ahead: every horizon up to H can use them
scale = y[:, :ORIGINS[0]].mean(axis=1, keepdims=True)  # each store's mean before
z = y / scale


def rows(stores_days):
    """Features of (store, day) pairs: the lags, the weekday one-hot, the day itself
    and the time of year, all known at any origin up to 14 days before."""
    s, d = stores_days
    lags = [z[s, d - k] for k in LAGS]
    week = np.eye(7)[shopworld.weekday(d)]
    year = [np.sin(2 * np.pi * d / 365), np.cos(2 * np.pi * d / 365)]
    return np.column_stack(lags + [week, d / 365] + year)


s_all, d_all = np.meshgrid(np.arange(len(y)), np.arange(max(LAGS), y.shape[1]),
                           indexing="ij")
s_all, d_all = s_all.ravel(), d_all.ravel()
X, target = rows((s_all, d_all)), z[s_all, d_all]


def backtest(model, X):
    """MAE in units over the rolling origins, each fit on the days before its origin."""
    err = []
    for o in ORIGINS:
        past, ahead = d_all < o, (d_all >= o) & (d_all < o + H)
        guess = model.fit(X[past], target[past]).predict(X[ahead])
        err.append(np.abs(guess - target[ahead]) * scale[s_all[ahead], 0])
    return np.concatenate(err).mean()


for name, model in (("linear regression", Ridge(alpha=1.0)),
                    ("gradient boosting", HistGradientBoostingRegressor(
                        max_iter=200, random_state=0))):
    print(f"{name:18s} on lags, weekday, trend and time of year: MAE "
          f"{backtest(model, X):.1f}")
