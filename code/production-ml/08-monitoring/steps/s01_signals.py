import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world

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


w, X, score, t = shop()
o = w.orders
month = o.day.between(240, 269).to_numpy()
fraud = month & (o.is_fraud == 1).to_numpy()
reviewed = month & (score >= REVIEW) & (score < t)
print(f"threshold {t}; days 240-269: {month.sum():,} orders, {fraud.sum()} frauds, "
      f"{reviewed.sum()} reviewed ({reviewed.sum() / month.sum():.1%})")
print("days after    inputs and  review    chargebacks known")
print("the order     scores      verdicts  (share of the frauds)")
for k in (0, 1, 2, 7, 14, 30, 60):
    verdicts = reviewed.sum() if k >= REVIEW_DAYS else 0
    by_then = (o.chargeback == 1) & (o.label_day < o.day + k + 1)
    known = (by_then.to_numpy() & fraud).sum() / fraud.sum()
    print(f"{k:10d}    {month.sum():10,}  {verdicts:8d}  {known:8.1%}")
