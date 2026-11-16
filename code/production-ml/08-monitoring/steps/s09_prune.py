import textwrap

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.driftdetect import psi
from lab.shopworld import features, make_world, weekday

params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)
INCIDENT = 270  # from this day fraud imitates good orders (chapter 7's concept shift)
REVIEW = 0.05   # passed orders scoring at least this go to the review team
REVIEW_DAYS = 2  # the team's verdict is known two days after the order


def cost(block, labels, amounts):
    """Chapter 1's cost: $25 a good order blocked, amount + $15 a fraud passed."""
    return (25 * (block & (labels == 0)).sum()
            + ((amounts + 15) * (~block & (labels == 1))).sum())


def shop(seed=0, incident=True):
    """The shop without its slow drift, with fraud changing tactics on day 270 or
    not; the model trained on days 0-149, its threshold chosen on days 150-209."""
    knobs = {"drift": 0, **({"concept": (INCIDENT, 1.0)} if incident else {})}
    w = make_world(seed=seed, knobs=knobs)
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


w, X, score, t = shop()
d, wd = alerts(w, X, score, t)
card = scorecard(d, fixed_band)
FLOOR = 0.5
keep = card.index[card.precision > FLOOR]
print(f"kept (precision above {FLOOR}): {', '.join(keep)}")
report = ", ".join(card.index.drop(keep))
print(textwrap.fill(report, 80, initial_indent="to the weekly report: ",
                    subsequent_indent=" " * 22))
for name, rows in (("all twelve", card), ("kept", card.loc[keep])):
    print(f"{name:10s}: {rows.pages.sum():3d} pages, {rows.true.sum():2d} true, "
          f"precision {rows.true.sum() / rows.pages.sum():.2f}, "
          f"first true page on day "
          f"{INCIDENT + min(int(v) for v in rows.delay if v.strip() != '-')}")
