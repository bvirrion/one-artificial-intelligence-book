"""Exercise 1: the table of s11 on the same fortnight without its bursts."""
import numpy as np
from _sim import load

ns = load("s11_seasonal.py", "\n\nrate, week2")
bursts = ns["demand"]()
smooth = ns["diurnal_rate"](np.arange(len(bursts)) / 60)
smooth = ns["MEAN"] * smooth / smooth.mean()
print("lag  headroom  curve     reactive above  hours   seasonal above  hours")
for lag in (5, 30, 60):
    for headroom in (0.0, 0.1):
        for name, rate in (("bursts", bursts), ("smooth", smooth)):
            r = ns["score"](rate, ns["serving"](ns["reactive"](rate, headroom), lag), range(7, 14))
            s = ns["score"](rate, ns["serving"](ns["seasonal"](rate, headroom, lag), lag), range(7, 14))
            print(f"{lag:3} {headroom:9.0%}  {name:7} {r[0]:15.3%} {r[1]:6.0f} {s[0]:16.3%} {s[1]:6.0f}")
