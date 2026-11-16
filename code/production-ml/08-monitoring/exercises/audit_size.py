"""Exercise 5: how large a random audit must be to see the incident within its month."""
import drift_monitor as M
import numpy as np

w, X, score, t = M.shop()
o = w.orders
y, passed = o.is_fraud.to_numpy(), score < t
normal = (o.day.between(210, 269).to_numpy()) & passed
incident = (o.day.between(270, 299).to_numpy()) & passed
print(f"fraud share among passed orders: normal {y[normal].mean():.2%}, "
      f"incident {y[incident].mean():.2%}")
print("audit  audited a day  detected (z > 2) in 200 audits  mean z")
for share in (0.01, 0.02, 0.05, 0.10, 0.20):
    zs = []
    for seed in range(200):
        pick = np.random.default_rng(seed).random(len(o)) < share
        a, b = y[normal & pick], y[incident & pick]
        pool = np.r_[a, b].mean()
        se = np.sqrt(pool * (1 - pool) * (1 / len(a) + 1 / len(b)))
        zs.append((b.mean() - a.mean()) / se if se > 0 else 0.0)
    zs = np.array(zs)
    per_day = (incident.sum() + normal.sum()) * share / 90
    print(f"{share:5.0%}  {per_day:13.0f}  {(zs > 2).mean():30.0%}  {zs.mean():6.2f}")
