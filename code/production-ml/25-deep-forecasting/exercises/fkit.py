"""Shared by the chapter 25 exercises: the steps' demand module, and one LightGBM fit at a
single origin with a chosen set of feature columns and a chosen training history."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import demand  # noqa: E402

ORIGIN, H = 688, 14
NAMES = ["lag 14", "lag 21", "lag 28", "28-day mean", "weekday", "year sin", "year cos",
         "holiday", "before holiday", "promotion", "days on sale", "item", "store"]


def fit_one(columns=None, history=None, origin=ORIGIN):
    """Forecasts (series, H) of LightGBM with item and store, fitted on the year before
    `origin` of `history` (default: the demand itself) using only `columns`."""
    history = demand.Y if history is None else history
    columns = list(range(len(NAMES))) if columns is None else list(columns)
    on = demand.ON_SALE[:, origin - 91:origin]
    sc = (history[:, origin - 91:origin] * on).sum(axis=1) / np.maximum(on.sum(axis=1), 1) + 0.1
    z = history / sc[:, None]
    s, d = demand.grid(np.arange(origin - 364, origin))
    s, d = s[demand.ON_SALE[s, d]], d[demand.ON_SALE[s, d]]
    cats = [columns.index(c) for c in (11, 12) if c in columns]
    model = lgb.LGBMRegressor(**demand.PARAMS)
    model.fit(demand.features(z, s, d, True)[:, columns], z[s, d], categorical_feature=cats)
    s2, d2 = demand.grid(np.arange(origin, origin + H))
    guess = model.predict(demand.features(z, s2, d2, True)[:, columns]).reshape(len(z), H)
    return np.where(demand.ON_SALE[:, origin:origin + H], np.maximum(guess, 0) * sc[:, None], 0)


def mase_one(forecast, origin=ORIGIN):
    """Mean MASE at one origin over the series the chapter scores."""
    i = demand.ORIGINS.index(origin)
    full = np.full((len(demand.ORIGINS), *forecast.shape), np.nan)
    full[i] = forecast
    return np.nanmean(demand.mase(full)[i])
