"""Forecasting the shop's daily orders: 20 stores over two years (chapter 24)."""
import numpy as np
from lab import shopworld

panel = shopworld.demand_panel(seed=0)  # units by store, item and day, generated
y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)  # (20, 730)
days = np.arange(y.shape[1])
print(f"{y.shape[0]} stores, {y.shape[1]} days; units a store-day "
      f"{y.mean(axis=1).min():.0f} to {y.mean(axis=1).max():.0f}")
share = y / y.mean(axis=1, keepdims=True)
names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
profile = [share[:, shopworld.weekday(days) == d].mean() for d in range(7)]
pairs = zip(names, profile, strict=True)
print("by weekday: " + " ".join(f"{n} {p:.2f}" for n, p in pairs))
print(f"second year over first: {y[:, 365:].sum() / y[:, :365].sum():.3f}")
hol = panel.groupby("day").holiday.first().to_numpy() == 1
print(f"holidays on days {', '.join(str(d) for d in days[hol])}: "
      f"{share[:, hol].mean():.2f} of a usual day")
print(f"days 350-357 and 715-722, before the year-end holidays: "
      f"{share[:, np.r_[350:358, 715:723]].mean():.2f}")
