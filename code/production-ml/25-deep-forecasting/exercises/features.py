"""Exercise 4: the global model at origin 688 without each group of features."""
from fkit import ORIGIN, H, demand, fit_one, mase_one

GROUPS = {"every feature": [],
          "without the lags and the 28-day mean": [0, 1, 2, 3],
          "without the calendar": [4, 5, 6, 7, 8],
          "without the promotion": [9],
          "without item and store": [11, 12]}
promo = demand.PROMO[demand.ITEM][:, ORIGIN:ORIGIN + H] == 1
actual = demand.Y[:, ORIGIN:ORIGIN + H]
for name, drop in GROUPS.items():
    f = fit_one([c for c in range(13) if c not in drop])
    ratio = f[promo].sum() / actual[promo].sum()
    print(f"{name:38s} MASE {mase_one(f):.3f}; on promotion days forecast / sold {ratio:.2f}")
