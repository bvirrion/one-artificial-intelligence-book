"""Exercise 8: the final two alerts against other incidents planted on day 270."""
import drift_monitor as M
import pandas as pd

INCIDENTS = {"concept (the chapter's)": None,
             "fraud wave x2": (("label", (270, 2.0)),),
             "device mix": (("covariate", (270, 1.0)),),
             "coupon campaign": (("harmless", (270, 1.0)),),
             "fraud ring, 14 days": (("ring", (270, 14, 1.0)),),
             "card testing, 14 days": (("card_testing", (270, 14)),)}
print("incident                 pages 270-299  first page  fraud passed a day:")
print(f"{'':49s}before   during")
for name, knobs in INCIDENTS.items():
    w, X, score, t = M.shop(knobs=knobs)
    d = M.daily(w, score, t)
    p = pd.concat([M.pages(M.budget_band(d, c, len(M.FINAL))) for c in M.FINAL],
                  axis=1).loc[M.INCIDENT:299]
    hit = p.any(axis=1)
    o = w.orders
    loss = (o.amount + 15).to_numpy() * (o.is_fraud.to_numpy() == 1) * (score < t)
    per_day = pd.Series(loss).groupby(o.day.to_numpy()).sum()
    before, during = (f"${per_day.loc[a:b].mean():,.0f}"
                      for a, b in ((210, 269), (270, 299)))
    first = hit.idxmax() if hit.any() else "-"
    n = p.to_numpy().sum()
    print(f"{name:24s} {n:13d}  {first!s:>10}  {before:>7}  {during:>7}")
