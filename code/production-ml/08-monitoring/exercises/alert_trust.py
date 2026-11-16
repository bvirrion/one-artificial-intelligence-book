"""Weekend problem: the threshold of one alert that minimises its expected cost, from
its false pages, its detection delay and the cost of a missed day, on three shops."""
import drift_monitor as M
import numpy as np
import pandas as pd

PAGE = 200  # dollars a false page costs: an assumption, about two hours of an engineer
SEEDS = (0, 1, 2)
Z = np.round(np.arange(1.0, 3.51, 0.25), 2)
rows, extra = [], []
for seed in SEEDS:
    w, X, score, t = M.shop(seed=seed)
    d = M.daily(w, score, t)
    o = w.orders
    loss = (o.amount + 15).to_numpy() * (o.is_fraud.to_numpy() == 1) * (score < t)
    per_day = pd.Series(loss).groupby(o.day.to_numpy()).sum()
    extra.append(per_day.loc[270:299].mean() - per_day.loc[210:269].mean())
    for z in Z:
        p = M.pages(M.window_band(d, "block_rate", z))
        late = M.window_band(d, "block_rate", z).loc[M.INCIDENT:299]
        delay = late.idxmax() - M.INCIDENT if late.any() else 30
        rows.append((seed, z, p.loc[210:269].sum(), delay))
df = pd.DataFrame(rows, columns=["seed", "z", "false", "delay"])
MISSED = float(np.mean(extra))
print(f"a missed day costs ${MISSED:,.0f} (fraud passed in the incident, less before), "
      f"a false page ${PAGE}")
print("   z  false pages a quarter  delay (days)  cost a quarter = pages + delay")
g = df.groupby("z").agg(false=("false", "mean"), delay=("delay", "mean"))
g["false_q"] = g["false"] * 90 / 60
g["cost"] = PAGE * g.false_q + MISSED * g.delay
for z, r in g.iterrows():
    cost, pg, late = (f"${v:,.0f}" for v in (r.cost, PAGE * r.false_q, MISSED * r.delay))
    print(f"{z:4.2f}  {r.false_q:21.1f}  {r.delay:12.1f}  {cost:>7} = {pg:>6} + {late:>7}")
best = g.cost.idxmin()
print(f"cheapest z {best}: {g.false_q[best]:.1f} false pages a quarter, "
      f"{g.delay[best]:.1f} days late")
print("per shop at that z:", ", ".join(
    f"seed {s} {int(f)} false / {int(dl)} days" for s, f, dl in
    df[df.z == best][["seed", "false", "delay"]].itertuples(index=False)))
