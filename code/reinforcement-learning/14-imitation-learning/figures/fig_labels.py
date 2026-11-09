"""Off-road share against the number of expert labels: more expert laps for cloning, or DAgger's iterations."""
import numpy as np
from common import cached, load, write_rows


def compute():
    nd = load("s08_dagger")
    rows = {"clone": [], "dagger": []}
    for seed in range(5):
        for laps in (40, 50, 60, 70):
            states, actions = nd["record"](nd["expert"], range(laps))
            rows["clone"].append([seed, len(states), nd["off_road"](nd["Clone"](states, actions, seed=seed)) / 20])
        states, actions = nd["record"](nd["expert"], range(40))
        rows["dagger"].append([seed, len(states), nd["off_road"](nd["Clone"](states, actions, seed=seed)) / 20])
        for _, labels, learner in nd["dagger"](states, actions, iterations=3, seed=seed):
            rows["dagger"].append([seed, labels, nd["off_road"](learner) / 20])
    return rows


rows = cached("labels", "s08_dagger", compute)
out = []
for name in ("clone", "dagger"):
    data = np.array(rows[name])
    for k in range(4):  # the k-th budget of each seed, in order
        at = data[k::4]
        out.append([name, float(np.mean(at[:, 1])), float(np.mean(at[:, 2])), float(at[:, 2].min()),
                    float(at[:, 2].max())])
write_rows("labels.csv", ["method", "labels", "off", "lowest", "highest"], out)
