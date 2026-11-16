"""Exercise 4: the planted label bug's effect with a paired bootstrap: the same detections
scored against clean and bugged labels on the same resampled scenes, at IoU 0.5 and 0.75."""
import _load  # noqa: F401
import numpy as np
from lab.detection import mean_ap
from smalldet import CLASSES, detect, test_set, trained

test = test_set()
found = detect(trained(), test)
rng = np.random.default_rng(0)
bugged = test_set()
for s in bugged:
    if s.slice["size"] == "large" and s.slice["colour"] == "colour":
        hit = rng.random(len(s.boxes)) < 0.05
        s.boxes[hit] += np.array([3, 0, 3, 0], np.float32)
idx = [i for i, s in enumerate(test) if s.slice["size"] == "large" and s.slice["colour"] == "colour"]


def score(scenes, j, t):
    return mean_ap([found[idx[k]] for k in j], [(scenes[idx[k]].boxes, scenes[idx[k]].labels) for k in j],
                   CLASSES, t)[0]


every = np.arange(len(idx))
for t in (0.5, 0.75):
    boot = np.random.default_rng(1)
    draws = [score(bugged, j, t) - score(test, j, t)
             for j in (boot.integers(0, len(idx), len(idx)) for _ in range(200))]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"IoU {t}: bugged minus clean {score(bugged, every, t) - score(test, every, t):+.3f}"
          f" (paired 95 % interval {lo:+.3f} to {hi:+.3f}), {len(idx)} scenes")
