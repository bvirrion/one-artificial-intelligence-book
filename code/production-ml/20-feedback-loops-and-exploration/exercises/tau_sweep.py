"""Exercise 4: a softer logging policy costs clicks and buys a steadier estimate."""
import numpy as np
from loopkit import upto

s11 = upto("s11_snips", "rows = []")
print("tau    logged click rate   IPS mean   IPS sd   truth")
for tau in (0.03, 0.1, 0.3, 1.0):
    s11.softmax.__defaults__ = (tau,)  # the logger's temperature
    rows = []
    for seed in range(10):
        users, shown, propensity, click = s11.log(100 + seed)
        target = s11.scores(s11.X2, s11.Y2, users).argmax(axis=1)
        truth = s11.world.show(users, target[:, None], day=s11.START,
                               seed=500 + seed)["click"].mean()
        rows.append((click.mean(), np.mean((target == shown) / propensity * click), truth))
    r = np.array(rows)
    print(f"{tau:4.2f}   {r[:, 0].mean():17.4f}   {r[:, 1].mean():8.4f}   "
          f"{r[:, 1].std():6.4f}   {r[:, 2].mean():.4f}")
