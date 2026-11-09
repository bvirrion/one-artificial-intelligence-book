"""The weekend problem: a claim from three seeds, the seeds it would need, and the bias of a maximum."""
import math

import numpy as np
from scipy import stats

dqn = np.array([0.20, 0.58, 0.55])
variant = np.array([0.36, 0.87, 0.55])
gap = variant.mean() - dqn.mean()
sd_d, sd_v = dqn.std(ddof=1), variant.std(ddof=1)
se = math.sqrt(sd_d**2 / 3 + sd_v**2 / 3)
dof = se**4 / ((sd_d**2 / 3) ** 2 / 2 + (sd_v**2 / 3) ** 2 / 2)
t = stats.t.ppf(0.975, dof)
print(f"means {dqn.mean():.4f} and {variant.mean():.4f}, gap {gap:.4f}; sds {sd_d:.4f} and {sd_v:.4f}")
print(f"Welch: standard error {se:.4f}, degrees of freedom {dof:.2f}, t {t:.3f},"
      f" interval [{gap - t * se:.4f}, {gap + t * se:.4f}]")
sigma = math.sqrt((sd_d**2 + sd_v**2) / 2)
n = 2 * (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2 * sigma**2 / gap**2
five_d, five_v = np.append(dqn, [0.59, 0.25]), np.append(variant, [0.74, 0.29])
print(f"with five seeds: means {five_d.mean():.4f} and {five_v.mean():.4f}, gap {five_v.mean() - five_d.mean():.4f}")
print(f"pooled sd {sigma:.4f}; seeds per arm for 80% power at 5%: {n:.1f}, so {math.ceil(n)}")
minutes = math.ceil(n) * 6 / 60
print(f"at 6 s a run: two methods {2 * minutes:.1f} min, seven variants {7 * minutes:.1f} min")
rng = np.random.default_rng(0)
draws = rng.normal(0.0, 1.0, size=(1_000_000, 7))
print(f"two arms: sigma / sqrt(pi) = {1 / math.sqrt(math.pi):.4f}; simulated {draws[:, :2].max(axis=1).mean():.4f};"
      f" better of two means of 3 seeds: {sigma / math.sqrt(math.pi) / math.sqrt(3):.4f}")
print(f"seven arms: simulated mean of the max {draws.max(axis=1).mean():.4f};"
      f" times sigma / sqrt(3) = {draws.max(axis=1).mean() * sigma / math.sqrt(3):.4f}")
