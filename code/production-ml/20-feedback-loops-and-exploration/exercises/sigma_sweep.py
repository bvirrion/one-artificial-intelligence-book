"""Exercise 6: how much should Thompson sampling trust its posterior?"""
import numpy as np
from loopkit import STEPS  # noqa: F401  (puts the steps on the path)
from loopshop import N_ITEMS, loop

print("sigma   value 0-9   value 50-59   value, all 60   top tenth, last night")
for sigma in (0.0, 0.5, 1.0, 2.0):
    run = loop(sigma=sigma)
    value = run["value"].mean(axis=1) / run["best"].mean(axis=1)
    c = np.sort(np.bincount(run["slates"][-1].ravel(), minlength=N_ITEMS))[::-1]
    print(f"{sigma:5.1f}   {value[:10].mean():9.4f}   {value[-10:].mean():11.4f}   "
          f"{value.mean():13.4f}   {c[:N_ITEMS // 10].sum() / c.sum():21.3f}")
