"""The problem: the simulated lift over popularity against the offline lift, their
ratio with an interval, and the users each test needs."""
import numpy as np
from lab.evalstats import items_for_power
from moviekit import upto

s = upto("s08_gap", "offline = ")
off = {n: s.recall(s.tops[n]) for n in ("popularity", "system")}
on = {n: s.launch(s.orders[n])[0].sum(axis=0) for n in ("popularity", "system")}
rng = np.random.default_rng(0)
draws = []
for _ in range(2_000):
    u = rng.integers(0, s.n_users, s.n_users)  # the same users in both worlds
    lo = off["system"][u].mean() / off["popularity"][u].mean() - 1
    ln = on["system"][u].mean() / on["popularity"][u].mean() - 1
    draws.append((lo, ln, ln / lo))
d = np.array(draws)
lo = off["system"].mean() / off["popularity"].mean() - 1
ln = on["system"].mean() / on["popularity"].mean() - 1
for name, est, col in (("offline lift", lo, 0), ("simulated lift", ln, 1),
                       ("ratio", ln / lo, 2)):
    low, high = np.quantile(d[:, col], [0.025, 0.975])
    print(f"{name:15s} {est:6.3f} [{low:.3f}, {high:.3f}]")
for name, a, b in (("offline", off["system"], off["popularity"]),
                   ("simulated", on["system"], on["popularity"])):
    diff = a - b
    sd = diff.std(ddof=1)
    print(f"{name:9s} gain {diff.mean():.4f}, sd per user {sd:.4f}, "
          f"users for power 0.8: {items_for_power(sd, diff.mean())}")
