"""Exercise 5: the deadline on the store read. For each deadline, the p99 of a request,
the share of requests scored with a default card age, and what those defaults cost on
days 300-329, for a default of -1, a missing value, and the median card age of
the training days."""
import debugging as D
import numpy as np

o, model, t = D.deploy()
rows = D.days(o, 300, 329)
y, amount = o.is_fraud.to_numpy()[rows], o.amount.to_numpy()[rows]
X = D.pipeline(o[rows])
ms = D.latency(True)
median = o.card_age_days[o.day < 180].median()
print("deadline  p99 (ms)  with default   cost per 1,000 with -1  missing  median")
for deadline in (3.0, 5.0, 10.0, 20.0, None):
    read = ms["read"] if deadline is None else np.minimum(ms["read"], deadline)
    p99 = np.percentile(ms["parse"] + read + ms["model"] + ms["log"], 99)
    share = 0.0 if deadline is None else (ms["read"] > deadline).mean()
    hit = np.random.default_rng(5).random(len(X)) < share
    costs = []
    for default in (-1.0, np.nan, median):
        Xd = X.copy()
        Xd.loc[hit, "card_age_days"] = default
        s = model.predict_proba(Xd)[:, 1]
        costs.append(D.cost(s >= t, y, amount) * 1000 / rows.sum())
    print(f"{deadline or 'none'!s:>8}  {p99:8.1f}  {share:12.1%}  {costs[0]:22.1f}"
          f"  {costs[1]:7.1f}  {costs[2]:6.1f}")
