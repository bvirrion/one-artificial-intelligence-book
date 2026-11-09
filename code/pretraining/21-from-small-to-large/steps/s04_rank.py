import itertools

import numpy as np
from lab.scaling import CHANGES, LADDER, effect_table
from scipy.stats import spearmanr

SEEDS = {"G1": (1, 2), "G3": (1, 2), "G4": (1,)}
table = effect_table(CHANGES, LADDER, SEEDS)  # every run is in the cache now
mean = {p.name: np.array([np.mean(row[p.name]) for row in table.values()]) for p in LADDER}
for a, b in itertools.combinations(mean, 2):
    rho = spearmanr(mean[a], mean[b]).statistic
    flips = [name for name, x, y in zip(table, mean[a], mean[b], strict=True) if np.sign(x) != np.sign(y)]
    print(f"{a} against {b}: rank correlation {rho:+.2f}; signs that flip: {', '.join(flips) or 'none'}")
