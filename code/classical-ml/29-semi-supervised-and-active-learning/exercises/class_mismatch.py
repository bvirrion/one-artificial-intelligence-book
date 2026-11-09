"""Exercise 6: classify digits 0 to 4 from 2 labels each; the unlabelled pool holds 600 rows of which a share
are digits 5 to 9, which the task does not contain. Self-training at threshold 0.7."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_curve import digits, fit  # noqa: E402


def run(share, seeds=10, size=600, tau=0.7, rounds=5):
    (Xp, yp), (Xt, yt) = digits()
    inside, outside = np.flatnonzero(yp < 5), np.flatnonzero(yp >= 5)
    test = yt < 5
    accs = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        lab = np.concatenate([rng.choice(np.flatnonzero(yp == c), 2, replace=False) for c in range(5)])
        free = np.setdiff1d(inside, lab)
        n_out = int(share * size)
        unl = np.r_[rng.choice(free, size - n_out, replace=False), rng.choice(outside, n_out, replace=False)]
        model = fit(Xp[lab], yp[lab])
        for _ in range(rounds):
            p = model.predict_proba(Xp[unl])
            keep = p.max(1) >= tau
            model = fit(np.vstack([Xp[lab], Xp[unl][keep]]), np.r_[yp[lab], model.classes_[p.argmax(1)][keep]])
        accs.append(model.score(Xt[test], yt[test]))
    return round(float(np.mean(accs)), 3)


def baseline(seeds=10):
    (Xp, yp), (Xt, yt) = digits()
    test = yt < 5
    accs = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        lab = np.concatenate([rng.choice(np.flatnonzero(yp == c), 2, replace=False) for c in range(5)])
        accs.append(fit(Xp[lab], yp[lab]).score(Xt[test], yt[test]))
    return round(float(np.mean(accs)), 3)


if __name__ == "__main__":
    print(baseline(), [run(s) for s in (0.0, 0.25, 0.5, 0.75)])
