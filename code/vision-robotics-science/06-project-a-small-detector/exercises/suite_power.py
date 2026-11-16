"""Exercise 8: how often a golden set of 200, 500 or 1,000 scenes drawn from the test set
flags the oversampled model's change on grey (paired 95 % interval entirely below zero);
10 draws of each size, 100 bootstrap samples each."""
import _load  # noqa: F401
import numpy as np
from lab.detection import mean_ap
from smalldet import CLASSES, detect, test_set, trained

test = test_set()
ref = detect(trained(), test)
new = detect(trained(oversample=("small", "grey", "texture", "crowded")), test)
grey = np.array([i for i, s in enumerate(test) if s.slice["colour"] == "grey"])
rng = np.random.default_rng(0)


def score(found, idx):
    return mean_ap([found[i] for i in idx], [(test[i].boxes, test[i].labels) for i in idx], CLASSES)[0]


for n in (200, 500, 1000):
    flagged, changes = 0, []
    for _ in range(10):
        pick = rng.choice(len(test), n, replace=False)
        idx = np.intersect1d(pick, grey)
        draws = [score(new, b) - score(ref, b) for b in (rng.choice(idx, len(idx)) for _ in range(100))]
        flagged += int(np.percentile(draws, 97.5) < 0)
        changes.append(score(new, idx) - score(ref, idx))
    print(f"golden set of {n:4d} scenes: flagged {flagged} of 10; change on grey from"
          f" {min(changes):+.3f} to {max(changes):+.3f}")
