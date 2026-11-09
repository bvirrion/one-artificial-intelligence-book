import itertools

import numpy as np
from lab.scaling import GridPoint, run_data

NAMES = ("small corpus", "junk", "near copies")
loss = {}
for small, junk, near in itertools.product((0, 1), repeat=3):  # 8 recipes, each run twice
    recipe = {"unique": 2**17 if small else None, "junk": "random" if junk else None,
              "share": 0.3 if junk else 0.0, "near": 0.3 if near else 0.0}
    loss[small, junk, near] = [run_data(GridPoint.tier("G3", 2**20, seed=s), {**recipe, "data_seed": s - 1})
                               ["held_out"] for s in (1, 2)]  # a second seed of the model and of the corpus

cells = np.array(list(loss))  # 8 x 3 of 0 and 1
y = np.array(list(loss.values()))  # 8 x 2 seeds
sd = np.sqrt(np.mean((y[:, 0] - y[:, 1]) ** 2) / 2)  # one run's seed noise, from the 8 pairs
se = sd / 2  # of a difference between two means of 8 runs each
print(f"one run's seed noise {sd:.4f}; an effect's standard error {se:.4f}")
sign = 2 * cells - 1
for k in (1, 2, 3):
    for combo in itertools.combinations(range(3), k):
        contrast = np.prod(sign[:, combo], axis=1)  # +1 or -1 for each cell
        effect = (contrast @ y.mean(axis=1)) / 4  # mean where +1 minus mean where -1
        print(f"{' x '.join(NAMES[i] for i in combo):35s}{effect:+8.4f}  ({effect / se:+6.1f} standard errors)")
old, new = np.mean(loss[1, 1, 0]), np.mean(loss[0, 0, 0])  # a small dirty corpus against a large clean one
print(f"large and clean against small and dirty: {new - old:+.4f}, which a team might call more data")
