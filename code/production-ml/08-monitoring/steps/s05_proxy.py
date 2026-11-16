import lightgbm as lgb
import numpy as np
import pandas as pd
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


w, X, score, t = shop()
o = w.orders
y = o.is_fraud.to_numpy()
passed = score < t
reviewed = passed & (score >= REVIEW)
audited = passed & (np.random.default_rng(0).random(len(o)) < 0.05)
print(f"audit: a random 5 % of passed orders, {audited.sum() / len(o):.1%} of orders")
print("days     frauds passed  frauds under  fraud share  fraud share among passed")
print("         a day (truth)  the review    reviewed     truth    audited")
for first in (210, 240, 270):
    m = o.day.between(first, first + 29).to_numpy()
    under = (m & (y == 1) & (score < REVIEW)).sum() / (m & (y == 1)).sum()
    print(f"{first}-{first + 29}  {(m & passed & (y == 1)).sum() / 30:13.1f}  "
          f"{under:12.0%}  {y[m & reviewed].mean():11.1%}  "
          f"{y[m & passed].mean():5.2%}  {y[m & audited].mean():5.2%} "
          f"({y[m & audited].sum()} of {(m & audited).sum()})")
