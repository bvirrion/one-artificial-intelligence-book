"""The problem: how far ahead Holt-Winters and gradient boosting beat seasonal naive,
in MASE paired by origin with 95 % intervals. Part I: horizons 1-14 from the chapter's
29 origins. Part II: Holt-Winters to 13 weeks ahead, from 46 origins starting a year in.
Part III: the same fitted states, forecast without the trend term."""
import numpy as np
from fkit import ORIGINS, holt_winters, scaled_errors, shopworld, y
from lab import forecasting
from sklearn.ensemble import HistGradientBoostingRegressor

scale = y[:, :ORIGINS[0]].mean(axis=1, keepdims=True)
z = y / scale
grid = np.meshgrid(np.arange(len(y)), np.arange(28, y.shape[1]), indexing="ij")
s_all, d_all = (a.ravel() for a in grid)
doy = d_all % 365
X = np.column_stack([z[s_all, d_all - k] for k in (14, 21, 28)]
                    + [np.eye(7)[shopworld.weekday(d_all)], d_all / 365,
                       np.sin(2 * np.pi * d_all / 365), np.cos(2 * np.pi * d_all / 365),
                       np.isin(doy, (0, 358, 359)), (doy >= 350) & (doy <= 357)])
model = HistGradientBoostingRegressor(max_iter=200, random_state=0)


def boosting(x, h):
    o = x.shape[-1]
    past, ahead = d_all < o, (d_all >= o) & (d_all < o + h)
    out = np.zeros((len(y), h))
    fit = model.fit(X[past], z[s_all[past], d_all[past]])
    out[s_all[ahead], d_all[ahead] - o] = fit.predict(X[ahead]) * scale[s_all[ahead], 0]
    return out


def without_trend(x, h):
    """Holt-Winters' level and season at the origin, its trend left out."""
    level, _, season = forecasting.holt_winters_states(x, *forecasting.fit_holt_winters(x))
    return level[..., None] + season[..., np.arange(h) % 7]


def gain(f, origins, h):
    """Seasonal naive's MASE minus the method's, per origin and horizon."""
    base = scaled_errors(y, forecasting.seasonal_naive, origins, h).mean(axis=1)
    return base - scaled_errors(y, f, origins, h).mean(axis=1)


def show(g):
    return f"{g.mean():+.3f} +- {1.96 * g.std(ddof=1) / np.sqrt(len(g)):.3f}"


print("Part I: MASE gain over seasonal naive by horizon 1-14, then the 95 % half-width")
for name, f in (("Holt-Winters", holt_winters), ("gradient boosting", boosting)):
    g = gain(f, ORIGINS, 14)
    half = 1.96 * g.std(axis=0, ddof=1) / np.sqrt(len(ORIGINS))
    print(f"{name}")
    print("  " + " ".join(f"{v:+.2f}" for v in g.mean(axis=0)))
    print("  " + " ".join(f"{v:.2f}" for v in half))
    print(f"  week 1 {show(g[:, :7].mean(axis=1))}; week 2 {show(g[:, 7:].mean(axis=1))}")
LONG = range(366, 730 - 91 + 1, 6)
for part, f in (("II: Holt-Winters", holt_winters),
                ("III: Holt-Winters without its trend", without_trend)):
    g = gain(f, LONG, 91)
    print(f"Part {part}, {len(LONG)} origins from day 366, gain by week ahead")
    for w in range(13):
        print(f"  week {w + 1:2d}: {show(g[:, 7 * w:7 * w + 7].mean(axis=1))}")
