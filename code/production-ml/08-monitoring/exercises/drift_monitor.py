"""Shared pieces of chapter 8's exercises, problem and figures: the steps' shop, model,
daily metrics, alert bands, pages, scorecard and budget (from steps s06 and s11)."""
import functools

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.driftdetect import psi
from lab.shopworld import features, make_world, weekday
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)
INCIDENT = 270
REVIEW = 0.05
REVIEW_DAYS = 2
FINAL = ["mean_score", "block_rate"]


def cost(block, labels, amounts):
    """Chapter 1's cost: $25 a good order blocked, amount + $15 a fraud passed."""
    return (25 * (block & (labels == 0)).sum()
            + ((amounts + 15) * (~block & (labels == 1))).sum())


@functools.lru_cache(maxsize=4)
def shop(seed=0, incident=True, knobs=None):
    """The shop without its slow drift, with fraud changing tactics on day 270 or
    not, or with other knobs (a tuple of items); the model trained on days 0-149,
    its threshold chosen on days 150-209. Cached: callers must not modify."""
    planted = dict(knobs) if knobs else {"concept": (INCIDENT, 1.0)} if incident else {}
    w = make_world(seed=seed, knobs={"drift": 0, **planted})
    o = w.orders
    X, y, amount = features(o), o.is_fraud.to_numpy(), o.amount.to_numpy()
    train, ref = (o.day < 150).to_numpy(), o.day.between(150, 209).to_numpy()
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    score = model.predict_proba(X)[:, 1]
    t = min(GRID, key=lambda t: cost(score[ref] >= t, y[ref], amount[ref]))
    return w, X, score, t


def daily(w, score, t, first=150, last=329):
    """One row per day: orders, blocked orders, block rate, mean score, weekday."""
    o = w.orders
    keep = o.day.between(first, last).to_numpy()
    df = pd.DataFrame({"day": o.day[keep], "block": score[keep] >= t,
                       "score": score[keep]})
    g = df.groupby("day")
    out = pd.DataFrame({"orders": g.size(), "blocked": g.block.sum(),
                        "mean_score": g.score.mean()})
    out["block_rate"] = out.blocked / out.orders
    out["weekday"] = weekday(out.index.to_numpy())
    return out


def fixed_band(d, col, z=2.0):
    """True on the days more than z standard deviations from the mean of the
    reference days 150-209."""
    ref = d.loc[150:209, col]
    return (d[col] - ref.mean()).abs() > z * ref.std()


def weekday_band(d, col, z=2.0):
    """True on the days whose value is more than z standard deviations from what
    the reference expects: the mean of the previous seven days (one of each
    weekday) times the weekday's share, both learnt on the reference days."""
    v = d[col]
    shape = v.loc[150:209].groupby(d.weekday).mean() / v.loc[150:209].mean()
    ratio = v / (v.shift(1).rolling(7).mean() * d.weekday.map(shape))
    ref = ratio.loc[157:209]
    return (ratio - ref.mean()).abs() > z * ref.std()


INPUTS = ["amount", "n_items", "account_age_days", "card_age_days", "hour_local",
          "category", "device"]


def alerts(w, X, score, t):
    """The dashboard's twelve daily metrics: four of the model's outputs, the PSI
    of its scores and of seven inputs, each day against the reference days."""
    d = daily(w, score, t)
    days, ref = w.orders.day.to_numpy(), w.orders.day.between(150, 209).to_numpy()
    s = pd.Series(score)
    for day in d.index:
        now = days == day
        d.loc[day, "psi_score"] = psi(s[ref], s[now])
        for col in INPUTS:
            d.loc[day, "psi_" + col] = psi(X[col][ref], X[col][now])
    return d.drop(columns="weekday"), d.weekday


def pages(fired):
    """An alert pages when it fires after a quiet day."""
    return fired & ~fired.shift(1, fill_value=False)


def scorecard(d, band, incident=(INCIDENT, 299), span=(210, 299)):
    """Per alert, over the span: its pages, the true ones (inside the incident),
    the alert precision, and the detection delay of the first true page."""
    rows = {}
    for col in d.columns:
        p = pages(band(d, col)).loc[span[0]:span[1]]
        true = p.loc[incident[0]:incident[1]]
        delay = f"{true.idxmax() - incident[0]:5d}" if true.any() else "    -"
        rows[col] = (int(p.sum()), int(true.sum()), true.sum() / max(p.sum(), 1), delay)
    return pd.DataFrame(rows, index=["pages", "true", "precision", "delay"]).T


BUDGET = 1 / 7  # false pages a day for the whole set: one a week


def weekly(d, col, n=7):
    """The trailing n days (a week by default): blocked over orders, the mean score
    of their orders, or the mean of the daily values."""
    if col == "block_rate":
        return d.blocked.rolling(n).sum() / d.orders.rolling(n).sum()
    if col == "mean_score":
        return (d.mean_score * d.orders).rolling(n).sum() / d.orders.rolling(n).sum()
    return d[col].rolling(n).mean()


def budget_band(d, col, k):
    """True when the trailing week leaves the band of the reference weeks, the
    band wide enough that k alerts, checked daily on independent days, would
    page BUDGET times a day between them."""
    v, z = weekly(d, col), norm.ppf(1 - BUDGET / k / 2)
    ref = v.loc[156:209]
    return (v - ref.mean()).abs() > z * ref.std()


def matured_auc(w, score, check, age=30, span=30, n_boot=100):
    """On day `check`, the AUC of the orders `age` to `age + span - 1` days old
    against the chargebacks known by then, and a 90 % bootstrap interval."""
    o = w.orders
    m = o.day.between(check - age - span, check - age - 1).to_numpy()
    lab, s = w.labels_known_at(check).to_numpy()[m], score[m]
    rng = np.random.default_rng(check)
    boot = [roc_auc_score(lab[i], s[i])
            for i in (rng.integers(0, len(s), len(s)) for _ in range(n_boot))]
    return roc_auc_score(lab, s), *np.quantile(boot, [0.05, 0.95])


def window_band(d, col, z, n=7):
    """budget_band with the width z and the window n given: the trailing n days
    against the reference windows that end on days 150 + n - 1 to 209."""
    v = weekly(d, col, n)
    ref = v.loc[150 + n - 1:209]
    return (v - ref.mean()).abs() > z * ref.std()
