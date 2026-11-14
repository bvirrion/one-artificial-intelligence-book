"""Exercise 8: a pure exponential decay of the winning error against one with a floor c,
error = c + a * r ** (year - 2010), fitted by least squares on log(error) over a grid of c."""
import numpy as np
from common import step

s = step("s05_fixed.py")
series = s["winners"](s["rows"])
t, e = np.array(list(series)) - 2010, np.array(list(series.values()))


def fit(c):
    slope, intercept = np.polyfit(t, np.log(e - c), 1)
    resid = np.log(c + np.exp(intercept + slope * t)) - np.log(e)
    return (resid ** 2).sum(), np.exp(slope)


best = min((fit(c)[0], c) for c in np.arange(0, 0.0224, 0.0005))
print(f"no floor: squared log error {fit(0.0)[0]:.4f}, yearly factor {fit(0.0)[1]:.3f}")
print(f"floor {best[1]:.2%}: squared log error {best[0]:.4f}, yearly factor {fit(best[1])[1]:.3f}")
