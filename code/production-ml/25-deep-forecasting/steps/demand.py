"""Chapter 25's demand panel, its local and global forecasters, and their backtest.

The panel is lab.shopworld's demand_panel: 20 stores x 75 items = 1,500 daily series
over 730 days, generated. Every forecaster is backtested from the five origins ORIGINS,
14 days apart, for H = 14 days. The global models (LightGBM, and a small torch network)
are fitted once per origin and configuration and cached with lab.runcache, so a step
that asks for them again reads the forecasts instead of refitting them.
"""
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from lab import forecasting, shopworld
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

H, ORIGINS = 14, (646, 660, 674, 688, 702)
LAGS = (14, 21, 28)  # at least H days old: known for every horizon
PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "n_jobs": 1,
          "deterministic": True, "force_row_wise": True, "verbose": -1, "seed": 0}

panel = shopworld.demand_panel(seed=0)
Y = panel.units.to_numpy().reshape(20 * 75, 730).astype(float)  # store * 75 + item
ITEM, STORE = np.tile(np.arange(75), 20), np.repeat(np.arange(20), 75)
PROMO = panel[panel.store == 0].promo.to_numpy().reshape(75, 730).astype(float)
LAUNCH = panel.groupby("item").launch_day.first().to_numpy().astype(int)
DAYS = np.arange(730)
ON_SALE = DAYS[None, :] >= LAUNCH[ITEM][:, None]
DOY = DAYS % 365
HOLIDAY = np.isin(DOY, (0, 358, 359)).astype(float)
BEFORE = ((DOY >= 350) & (DOY <= 357)).astype(float)
ACTUAL = np.stack([Y[:, o:o + H] for o in ORIGINS])  # (origin, series, horizon)


def grid(days):
    """Every (series, day) pair for the given days, as two flat arrays."""
    s, d = np.meshgrid(np.arange(len(Y)), days, indexing="ij")
    return s.ravel(), d.ravel()


def scale(o, leak=False):
    """Each series' mean on its days on sale among the 91 before origin o, plus 0.1;
    with leak, its mean over all 730 days, the forecast weeks included."""
    days = slice(0, 730) if leak else slice(o - 91, o)
    sold, on = (Y * ON_SALE)[:, days].sum(axis=1), ON_SALE[:, days].sum(axis=1)
    return sold / np.maximum(on, 1) + 0.1


def features(z, s, d, ids=False):
    """Rows for (series s, day d): lags and a 28-day mean of the scaled series (missing,
    not zero, before the launch), the calendar and the planned promotion."""
    zs = np.where(ON_SALE, z, np.nan)
    lags = [zs[s, d - k] for k in LAGS]
    window = np.stack([zs[s, d - k] for k in range(14, 42)])
    with warnings.catch_warnings():  # a window wholly before the launch has no mean
        warnings.simplefilter("ignore", RuntimeWarning)
        recent = np.nanmean(window, axis=0)
    year = [np.sin(2 * np.pi * d / 365), np.cos(2 * np.pi * d / 365)]
    cols = lags + [recent, shopworld.weekday(d)] + year + [
        HOLIDAY[d], BEFORE[d], PROMO[ITEM[s], d], d - LAUNCH[ITEM[s]]]
    if ids:
        cols += [ITEM[s], STORE[s]]
    return np.column_stack(cols)


def _gbm(spec):
    out = np.zeros((len(ORIGINS), len(Y), H))
    for i, o in enumerate(ORIGINS):
        sc = scale(o, spec["leak"])
        z = Y / sc[:, None]
        s, d = grid(np.arange(o - spec["window"], o))
        keep = ON_SALE[s, d]
        extra = {"objective": spec["objective"]}
        if spec["alpha"] is not None:
            extra["alpha"] = spec["alpha"]
        model = lgb.LGBMRegressor(**PARAMS, **extra)
        cat = {"categorical_feature": [11, 12]} if spec["ids"] else {}
        s, d = s[keep], d[keep]
        model.fit(features(z, s, d, spec["ids"]), z[s, d], **cat)
        s2, d2 = grid(np.arange(o, o + H))
        guess = model.predict(features(z, s2, d2, spec["ids"])).reshape(len(Y), H)
        out[i] = np.where(ON_SALE[:, o:o + H], np.maximum(guess, 0) * sc[:, None], 0.0)
    return out


class Net(torch.nn.Module):
    """28 scaled days, the 14 target days' calendar and an item embedding -> 14 days."""

    def __init__(self, hidden=64, dim=4):
        super().__init__()
        self.item = torch.nn.Embedding(75, dim)
        self.body = torch.nn.Sequential(
            torch.nn.Linear(28 + 3 * 14 + 9 + dim, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, H))

    def forward(self, x, item):
        return self.body(torch.cat([x, self.item(item)], dim=1))


def windows(z, s, t):
    """Inputs for forecasts made at day t of series s: the last 28 days (0 before the
    launch), the next 14 days' promotion, holiday and pre-holiday flags, the weekday of
    day t and the time of year."""
    zs = np.where(ON_SALE, z, 0.0)
    past = zs[s[:, None], t[:, None] + np.arange(-28, 0)]
    ahead = t[:, None] + np.arange(H)
    cal = [PROMO[ITEM[s][:, None], ahead], HOLIDAY[ahead], BEFORE[ahead],
           np.eye(7)[shopworld.weekday(t)], np.sin(2 * np.pi * t / 365)[:, None],
           np.cos(2 * np.pi * t / 365)[:, None]]
    return np.concatenate([past] + cal, axis=1).astype(np.float32)


def _mlp(spec):
    out = np.zeros((len(ORIGINS), len(Y), H))
    for i, o in enumerate(ORIGINS):
        torch.manual_seed(0)
        sc = scale(o) if spec["scaled"] else np.ones(len(Y))
        z = Y / sc[:, None]
        s, t = grid(np.arange(o - 364, o - H + 1))
        keep = ON_SALE[s, t]
        s, t = s[keep], t[keep]
        x = torch.tensor(windows(z, s, t))
        ahead = z[s[:, None], t[:, None] + np.arange(H)]
        target = torch.tensor(ahead, dtype=torch.float32)
        item = torch.tensor(ITEM[s])
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=spec["lr"])
        rng = np.random.default_rng(0)
        for _ in range(spec["epochs"]):
            for b in np.array_split(rng.permutation(len(x)), len(x) // 512):
                loss = torch.mean((net(x[b], item[b]) - target[b]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
        every = np.arange(len(Y))
        with torch.no_grad():
            guess = net(torch.tensor(windows(z, every, np.full(len(Y), o))),
                        torch.tensor(ITEM)).numpy()
        out[i] = np.where(ON_SALE[:, o:o + H], np.maximum(guess, 0) * sc[:, None], 0.0)
    return out


KINDS = {"gbm": ({"objective": "l2", "alpha": None, "ids": False, "leak": False,
                  "window": 364}, _gbm),
         "mlp": ({"scaled": True, "epochs": 4, "lr": 1e-3}, _mlp)}


def _stem(kind, spec):
    code = Path(__file__).read_text(encoding="utf8")
    return f"pml-demand-{kind}-" + fingerprint(json.dumps(spec, sort_keys=True), code)


def _run(kind, name):
    spec = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    begin = time.perf_counter()
    out = KINDS[kind][1](spec)
    atomic_save(torch.tensor(out), cache_dir() / f"{name}.pt")
    atomic_json({**spec, "seconds": round(time.perf_counter() - begin)},
                cache_dir() / f"{name}.json")


def forecasts(kind, **changes):
    """(forecasts (origin, series, horizon), report) of a global model, fitted once."""
    spec = {**KINDS[kind][0], **changes}
    name = _stem(kind, spec)
    if not (cache_dir() / f"{name}.pt").exists():
        atomic_json(spec, cache_dir() / f"{name}.spec.json")
    cached_run(name, [sys.executable, str(Path(__file__).resolve()), kind, name])
    report = json.loads((cache_dir() / f"{name}.json").read_text(encoding="utf8"))
    return torch.load(cache_dir() / f"{name}.pt", weights_only=True).numpy(), report


COMBOS = np.array(list(itertools.product(*forecasting.HW_GRID)))  # 60 settings


def one_step_sse(x, start=28, m=7):
    """One-step squared error of every Holt-Winters setting on every series, shape
    (60, series): lab.forecasting's recursion, run for all settings at once."""
    a, b, g = (COMBOS[:, k, None] for k in range(3))
    first, second = x[:, :m].mean(-1), x[:, m:2 * m].mean(-1)
    trend = np.broadcast_to((second - first) / m, (len(COMBOS), len(x))).copy()
    level = np.broadcast_to(first + trend[0] * (m - 1) / 2, trend.shape).copy()
    season = np.broadcast_to(x[:, :m] - first[:, None], trend.shape + (m,)).copy()
    sse = np.zeros(trend.shape)
    for t in range(m, x.shape[1]):
        j = t % m
        if t >= start:
            sse += (x[:, t] - level - trend - season[..., j]) ** 2
        prev = level
        level = a * (x[:, t] - season[..., j]) + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
        season[..., j] = g * (x[:, t] - level) + (1 - g) * season[..., j]
    return sse


def local_hw(x, h):
    """Holt-Winters with each series' own (alpha, beta, gamma), by one-step error."""
    best = COMBOS[one_step_sse(x).argmin(axis=0)]
    return forecasting.holt_winters(x, h, best[:, 0], best[:, 1], best[:, 2])


def backtest(f):
    """A local forecaster's forecasts from every origin: (origin, series, horizon)."""
    return forecasting.rolling_origin(Y, f, ORIGINS, H)[0]


def mase(forecast):
    """MASE per origin and series, scaled by the seasonal naive error on the series'
    days on sale before the origin; NaN for a series with fewer than 28 such days, or
    none that differ."""
    out = np.full(ACTUAL.shape[:2], np.nan)
    for i, o in enumerate(ORIGINS):
        for s in range(len(Y)):
            hist = Y[s, LAUNCH[ITEM[s]]:o]
            if len(hist) >= 28:
                sc = forecasting.seasonal_scale(hist)
                if sc > 0:
                    out[i, s] = np.abs(ACTUAL[i, s] - forecast[i, s]).mean() / sc
    return out


VOLUME = Y[:, 365:ORIGINS[0]].mean(axis=1)  # mean units a day before the first origin
TIER = np.digitize(VOLUME, [1, 10])  # 0: under 1 a day, 1: 1 to 10, 2: over 10


if __name__ == "__main__":
    _run(sys.argv[1], sys.argv[2])
