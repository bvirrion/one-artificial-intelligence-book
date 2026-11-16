"""Shared by the chapter 24 exercises: the 20 store series, the backtest's origins, the
two fitted classical forecasters, and MASE per origin and horizon."""
import numpy as np
from lab import forecasting, shopworld

panel = shopworld.demand_panel(seed=0)
y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)
H = 14
ORIGINS = range(548, 730 - H + 1, 6)


def holt_winters(x, h):
    return forecasting.holt_winters(x, h, *forecasting.fit_holt_winters(x))


def scaled_errors(series, f, origins=ORIGINS, h=H):
    """|error| / the history's seasonal-naive scale: (origin, series, horizon)."""
    forecast, actual = forecasting.rolling_origin(series, f, origins, h)
    return np.stack([np.abs(actual[i] - forecast[i])
                     / forecasting.seasonal_scale(series[..., :o])[..., None]
                     for i, o in enumerate(origins)])
