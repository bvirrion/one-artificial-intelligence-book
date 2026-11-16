"""Exercise: the diversity radius of a batch of 8; no radius is greedy. Hits found in five
rounds (50 hours, 10 random then 5 batches), and close pairs in round 1, 100 runs each."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import simlab  # noqa: E402


def loop(lab, rng, radius):
    order = list(rng.permutation(len(lab.truth))[:10])
    seen = [lab.measure(i, rng) for i in order]
    while len(order) < 50:
        model = simlab._fit("gp", lab.x[order], np.array(seen), 0)
        mu, sd = simlab._predict("gp", model, lab.x)
        score = simlab.expected_improvement(mu, sd, max(seen))
        score[order] = -np.inf
        picks = []
        for _ in range(8):
            k = int(np.argmax(score))
            picks.append(k)
            score[k] = -np.inf
            if radius is not None:
                score[np.linalg.norm(lab.x - lab.x[k], axis=1) < radius] = -np.inf
        order += picks
        seen += [lab.measure(i, rng) for i in picks]
    return np.array(order)


lab = simlab.Lab()
for radius in (None, 0.5, 1.0, 2.0, 3.0):
    runs = [loop(lab, np.random.default_rng(s), radius) for s in range(100)]
    close = [(np.linalg.norm(lab.x[o[10:18], None] - lab.x[None, o[10:18]], axis=-1)
              [np.triu_indices(8, 1)] < 1.0).sum() for o in runs]
    hits = np.mean([lab.hits[o].sum() for o in runs])
    print(f"radius {radius or 0:.1f}: hits in 50 hours {hits:.2f}, close pairs in round 1 "
          f"{np.mean(close):.1f}")
