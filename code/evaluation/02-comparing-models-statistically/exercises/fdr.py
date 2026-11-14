"""Exercise 8: twenty variants, five of them truly better by 0.03. What do the three rules find?"""
import numpy as np
from lab.evalstats import bh, holm, paired_diff

rng = np.random.default_rng(12)
n, q, real = 1200, 0.145, 5
found = {"uncorrected": [], "Holm": [], "BH": []}
for _ in range(1000):
    p = []
    for v in range(20):
        mu = 0.03 if v < real else 0.0
        d = rng.choice([1.0, -1.0, 0.0], size=n, p=[(q + mu) / 2, (q - mu) / 2, 1 - q])
        p.append(paired_diff(d, np.zeros(n)).p)
    for name, rejected in (("uncorrected", [x < 0.05 for x in p]), ("Holm", holm(p)), ("BH", bh(p))):
        true = sum(rejected[:real])
        false = sum(rejected[real:])
        found[name].append((true, false, false / max(true + false, 1)))
for name, rows in found.items():
    r = np.array(rows)
    print(f"{name:<11} true finds {r[:, 0].mean():.2f} of {real}  false finds {r[:, 1].mean():.2f}  "
          f"any false {np.mean(r[:, 1] > 0):.3f}  false share {r[:, 2].mean():.3f}")
