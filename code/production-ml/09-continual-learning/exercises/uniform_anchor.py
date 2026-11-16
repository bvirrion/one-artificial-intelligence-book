"""Exercise 7: does the Fisher weighting matter? The anchor's penalty with the
Fisher diagonal against the same total strength spread evenly over the weights."""
import continual as C
import numpy as np

o, day, Z, names = C.winter_shop()
_, _, hist = C.online(o, day, Z)
anchor = hist[394]
F = C.fisher(anchor, Z[(day >= 334) & (day <= 364)])
dec, moving = day >= 699, (day >= 395) & (day <= 544)
app, desktop = names.index("device_app"), names.index("device_desktop")
print("penalty                  second December  days 395-544  app minus desktop")
penalties = {"none": np.zeros(len(F))}
for k in (1, 10):
    penalties[f"Fisher, strength {k}"] = k * F
    penalties[f"even, the same total {k}"] = np.full(len(F), k * F.mean())
for name, s in penalties.items():
    score, t, h = C.online(o, day, Z, anchor=lambda d, s=s: (anchor, s) if d > 394 and s.any() else None)
    print(f"{name:23s}  {C.cost(o, score[dec] >= t, dec):15.0f}"
          f"  {C.cost(o, score[moving] >= t, moving):12.0f}"
          f"  {h[545][app] - h[545][desktop]:17.2f}")
