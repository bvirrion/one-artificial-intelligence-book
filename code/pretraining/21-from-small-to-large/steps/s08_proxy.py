from dataclasses import replace

import numpy as np
from lab.scaling import CHANGES, LADDER, effect_table, run_change, run_point
from scipy.stats import spearmanr

SEEDS = {"G1": (1, 2), "G3": (1, 2), "G4": (1,)}
table = effect_table(CHANGES, LADDER, SEEDS)
target = np.array([np.mean(row["G4"]) for row in table.values()])


def seconds(p, seeds):
    """What a round of the five changes and their plain runs costs at one size, from the runs' own clocks."""
    runs = [run_point(replace(p, seed=s)) for s in seeds]
    runs += [run_change(recipe(replace(p, seed=s)), model) for s in seeds for model, recipe in CHANGES.values()]
    return sum(r["seconds"] for r in runs)


full = seconds(LADDER[-1], SEEDS["G4"])
for p in LADDER[:-1]:
    proxy = np.array([np.mean(row[p.name]) for row in table.values()])
    agree = np.mean(np.sign(proxy) == np.sign(target))
    print(f"{p.name} as a proxy for G4: rank correlation {spearmanr(proxy, target).statistic:+.2f}, "
          f"signs agree {agree:.0%}, cost {seconds(p, SEEDS[p.name]) / full:.2f} of a G4 round ({full:.0f} s)")
