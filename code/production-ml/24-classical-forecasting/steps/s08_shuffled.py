"""Forecasting the shop's daily orders: 20 stores over two years (chapter 24)."""
import numpy as np
from lab import shopworld
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

panel = shopworld.demand_panel(seed=0)  # units by store, item and day, generated
y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)  # (20, 730)
H = 14
ORIGINS = range(548, 730 - H + 1, 6)  # 29 origins, 6 days apart: every weekday

LAGS = (14, 21, 28)  # known 14 days ahead: every horizon up to H can use them
scale = y[:, :ORIGINS[0]].mean(axis=1, keepdims=True)  # each store's mean before
z = y / scale


def rows(stores_days):
    """Features of (store, day) pairs: the lags, the weekday and the day itself."""
    s, d = stores_days
    lags = [z[s, d - k] for k in LAGS]
    return np.column_stack(lags + [shopworld.weekday(d), d])


s_all, d_all = np.meshgrid(np.arange(len(y)), np.arange(max(LAGS), y.shape[1]),
                           indexing="ij")
s_all, d_all = s_all.ravel(), d_all.ravel()
X, target = rows((s_all, d_all)), z[s_all, d_all]
model = HistGradientBoostingRegressor(max_iter=200, random_state=0)
scored = d_all >= ORIGINS[0]  # the backtest's half year
shuffled = np.zeros_like(target)
for train, test in KFold(5, shuffle=True, random_state=0).split(X):
    shuffled[test] = model.fit(X[train], target[train]).predict(X[test])
err = np.abs(shuffled - target) * scale[s_all, 0]
print(f"shuffled 5-fold, lags {LAGS}: MAE {err[scored].mean():.1f} "
      "on the last half year")
honest = []
for o in ORIGINS:
    past, ahead = d_all < o, (d_all >= o) & (d_all < o + H)
    fit = model.fit(X[past], target[past])
    miss = np.abs(fit.predict(X[ahead]) - target[ahead])
    honest.append(miss * scale[s_all[ahead], 0])
print(f"rolling origin, the same model: MAE {np.concatenate(honest).mean():.1f} "
      f"over {len(ORIGINS)} origins")
