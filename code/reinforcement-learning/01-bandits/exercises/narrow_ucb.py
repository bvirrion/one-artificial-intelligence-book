"""Is UCB1's slowness at 1000 pulls the width of its bonus? The same index with the bonus scaled, on two instances."""
import numpy as np
from common import functions

f = functions()


def scaled(c):
    def choose(estimates, counts, t, rng):
        index = estimates + c * np.sqrt(2 * np.log(max(t, 1)) / np.maximum(counts, 1))
        a = (index + 1e-9 * rng.random(index.shape)).argmax(axis=1)
        never = counts == 0
        some = never.any(axis=1)
        a[some] = never[some].argmax(axis=1)
        return a
    return choose


rng = np.random.default_rng(11)
for title, means in (("uniform means", rng.uniform(0.0, 1.0, size=(2000, 10))),
                     ("hard", np.tile([0.5] + [0.45] * 9, (2000, 1)))):
    for c in (1.0, 0.5, 0.25, 0.1):
        chosen, _ = f["play"](means, scaled(c), 1000, rng)
        print(f"{title}, bonus x {c:4.2f}: regret at 1000 = {f['regret'](means, chosen)[:, -1].mean():6.1f}")
