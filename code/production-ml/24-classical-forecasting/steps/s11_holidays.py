"""Forecasting the shop's daily orders: 20 stores over two years (chapter 24)."""
import numpy as np
from lab import shopworld
from sklearn.ensemble import HistGradientBoostingRegressor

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


def backtest(model, X, origins=ORIGINS):
    """MAE in units over the rolling origins, each fit on the days before its origin."""
    err = []
    for o in origins:
        past, ahead = d_all < o, (d_all >= o) & (d_all < o + H)
        guess = model.fit(X[past], target[past]).predict(X[ahead])
        err.append(np.abs(guess - target[ahead]) * scale[s_all[ahead], 0])
    return np.concatenate(err).mean()


model = HistGradientBoostingRegressor(max_iter=200, random_state=0)
doy = d_all % 365
holiday = np.isin(doy, (0, 358, 359)).astype(float)  # on the calendar a year ahead
before = ((doy >= 350) & (doy <= 357)).astype(float)  # the shopping days before them
others = (z.sum(axis=0)[d_all] - z[s_all, d_all]) / (len(y) - 1)  # known only after
calendar = np.column_stack([X, holiday, before])
leaky = np.column_stack([calendar, others])
for name, features in (("as before", X),
                       ("+ the holidays and the days before", calendar),
                       ("+ the other stores' sales that day", leaky)):
    print(f"gradient boosting {name:36s} MAE {backtest(model, features):.1f}")
YEAR_END = (704, 710, 716)  # the origins whose 14 days hold the year-end
print(f"  origins {YEAR_END}: MAE {backtest(model, X, YEAR_END):.1f} without the "
      f"calendar, {backtest(model, calendar, YEAR_END):.1f} with it")
