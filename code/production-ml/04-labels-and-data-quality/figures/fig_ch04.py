"""Write the chart data of ch. 4: observed and true fraud rate by order age on day 300 (rate_by_age.csv), the
calibration of the naive, mature and weighted models on the test days (calibration.csv), and the planted
wrong labels confident learning flags, by kind (found.csv), and the weekend problem's log loss against the gap
between the training window and the retrain (maturity.csv)."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import features, make_world
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/production-ml/04-labels-and-data-quality"
OUT.mkdir(parents=True, exist_ok=True)
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
w = make_world(seed=0)
o = w.orders
X, truth = features(o), o.is_fraud.to_numpy()
today, window = 300, 60
known = w.labels_known_at(today).to_numpy()

past = o.day < today
weeks = (today - 1 - o.day[past]) // 7
rates = pd.DataFrame({"observed": known[past], "true": truth[past]}).groupby(weeks).mean()
rates = rates.head(13).mul(100).round(3)
rates.index.name = "week"
rates.to_csv(OUT / "rate_by_age.csv")

test = (o.day >= today).to_numpy()
naive = o.day.between(today - window, today - 1).to_numpy()
mature = o.day.between(today - 2 * window, today - window - 1).to_numpy()
old = o[(o.chargeback == 1) & (o.day < today - 2 * window)]
delays = np.sort(old.label_day - old.day)
seen = np.searchsorted(delays, (today - o.day).to_numpy(), side="right") / len(delays)
weight = np.where(known == 1, 1 / np.clip(seen, 0.05, 1), 1.0)
cal = {}
for name, rows, wt in (("naive", naive, None), ("mature", mature, None), ("weighted", naive, weight)):
    model = lgb.LGBMClassifier(**params)
    model.fit(X[rows], known[rows], sample_weight=None if wt is None else wt[rows])
    p = model.predict_proba(X[test])[:, 1]
    bins = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    frame = pd.DataFrame({"score": p, "true": truth[test]}).groupby(bins.to_numpy()).mean()
    cal[f"{name}_score"] = frame.score.mul(100).round(3).to_numpy()
    cal[f"{name}_true"] = frame.true.mul(100).round(3).to_numpy()
pd.DataFrame(cal, index=pd.Index(range(1, 11), name="decile")).to_csv(OUT / "calibration.csv")

label = known
train = (o.day < 240).to_numpy()
week = (o.day.between(150, 156) & (o.category == "digital")).to_numpy()
flip = np.random.default_rng(0).random(len(o)) < 0.01
noisy = label.copy()
noisy[week] = 1
noisy[flip] = 1 - noisy[flip]
kind = np.select([flip, week & (label == 0), label != truth],
                 ["random flip", "review team", "chargeback error"], "correct")
Xt, y = X[train], noisy[train]
p1 = np.zeros(len(y))
for fit, held in StratifiedKFold(4, shuffle=True, random_state=0).split(Xt, y):
    p1[held] = lgb.LGBMClassifier(**params).fit(Xt.iloc[fit], y[fit]).predict_proba(Xt.iloc[held])[:, 1]
probs = np.column_stack([1 - p1, p1])
t = np.array([probs[y == j, j].mean() for j in (0, 1)])
above = probs >= t
guess = np.where(above.all(axis=1), probs.argmax(axis=1), np.where(above[:, 1], 1, 0))
guess[~above.any(axis=1)] = -1
flag = (guess >= 0) & (guess != y)
k = kind[train]
found = pd.DataFrame([{"kind": name, "wrong": int((k == name).sum()), "flagged": int(flag[k == name].sum())}
                      for name in ("chargeback error", "random flip", "review team")])
found["missed"] = found.wrong - found.flagged
found.to_csv(OUT / "found.csv", index=False)
sweep = []
for gap in (0, 7, 14, 21, 30, 45, 60, 90):  # exercises/maturity.py, the log loss only
    losses = []
    for t in (210, 240, 270):
        lab = w.labels_known_at(t).to_numpy()
        rows = o.day.between(t - gap - window, t - gap - 1).to_numpy()
        held = o.day.between(t, t + 29).to_numpy()
        p = lgb.LGBMClassifier(**params).fit(X[rows], lab[rows]).predict_proba(X[held])[:, 1]
        losses.append(log_loss(truth[held], p))
    sweep.append({"gap": gap, "log_loss": round(float(np.mean(losses)), 5)})
pd.DataFrame(sweep).to_csv(OUT / "maturity.csv", index=False)
print(rates.to_string(), pd.DataFrame(cal).round(2).to_string(), found.to_string(), sep="\n")
