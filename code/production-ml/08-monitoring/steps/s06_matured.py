import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import features, make_world, weekday
from sklearn.metrics import roc_auc_score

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


w, X, score, t = shop()
checks = {c: matured_auc(w, score, c) for c in range(240, 330, 5)}
ref = np.array([checks[c][0] for c in range(240, 275, 5)])  # orders before day 240
floor = ref.mean() - 3 * ref.std(ddof=1)
print(f"reference checks 240-270: AUC {ref.mean():.3f} +- {ref.std(ddof=1):.3f}; "
      f"alert below {floor:.3f}")
early = w.orders.day.between(180, 239).to_numpy()
print(f"their orders, days 180-239, on true labels: AUC "
      f"{roc_auc_score(w.orders.is_fraud[early], score[early]):.3f}")
for c, (auc, lo, hi) in checks.items():
    flag = "  ALERT" if auc < floor else ""
    print(f"day {c}: orders of days {c - 60}-{c - 31}  AUC {auc:.3f} "
          f"[{lo:.3f}, {hi:.3f}]{flag}")
