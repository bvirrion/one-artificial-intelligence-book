"""The weekend problem: nine changes (the five of s03 and four peaks other than each rung's recipe), each smaller
rung as a proxy for G4, on seed 1."""
import numpy as np
from lab.scaling import CHANGES, GRIDS, LADDER, run_change, run_point
from scipy.stats import spearmanr

NOISE = {"G1": 0.0056, "G3": 0.0121}  # one seed's effect, from s05
PEAKS = (2e-3, 4e-3, 1.6e-2, 3.2e-2)
effects = {}
for p in LADDER:
    plain = run_point(p)["held_out"]
    row = [run_change(recipe(p), model)["held_out"] - plain for model, recipe in CHANGES.values()]
    by_peak = {q.config().peak: run_point(q)["held_out"] for q in GRIDS["peaks"] if q.name == p.name}
    effects[p.name] = np.array(row + [by_peak[lr] - plain for lr in PEAKS])
names = list(CHANGES) + [f"peak {lr:g}" for lr in PEAKS]
print(f"{'change':17s}" + "".join(f"{k:>9s}" for k in effects))
for i, name in enumerate(names):
    print(f"{name:17s}" + "".join(f"{effects[k][i]:+9.4f}" for k in effects))
for k in ("G1", "G3"):
    big = np.abs(effects[k]) > 2 * NOISE[k]
    same = np.sign(effects[k]) == np.sign(effects["G4"])
    print(f"{k} for G4: rank correlation {spearmanr(effects[k], effects['G4']).statistic:+.2f}, signs agree "
          f"{same.sum()} of 9; beyond two noises {big.sum()}, of which {(big & same).sum()} with G4's sign")
    for t in (0.02, 0.05, 0.1):
        sel = np.abs(effects[k]) > t
        print(f"   effects above {t}: {sel.sum()}, with G4's sign {(sel & same).sum()}")
