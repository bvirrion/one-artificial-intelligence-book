"""Exercise 4: self-training at threshold 0.95 with at most as many new pseudo-labels per digit as the rarest
confident digit has: the class balance kept, against plain thresholding."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_curve import digits, fit, stratified  # noqa: E402


def balanced(Xp, yp, lab, tau=0.95, rounds=5, per_round=20):
    """Each round, for every digit, add its `per_round` most confident unlabelled rows above tau, but only
    if every digit has that many; otherwise add the same smaller number for each digit."""
    unl = np.setdiff1d(np.arange(len(yp)), lab)
    X, y = Xp[lab], yp[lab]
    model = fit(X, y)
    for _ in range(rounds):
        p = model.predict_proba(Xp[unl])
        guess, conf = p.argmax(1), p.max(1)
        k = min(per_round, min(np.sum((guess == c) & (conf >= tau)) for c in range(10)))
        k = max(k, 1)  # one per digit at least: the most confident of each, even below tau
        take = np.concatenate([np.flatnonzero(guess == c)[np.argsort(-conf[guess == c])[:k]] for c in range(10)])
        X, y = np.vstack([X, Xp[unl][take]]), np.r_[y, guess[take]]
        unl = np.delete(unl, take)
        model = fit(X, y)
    return model


def plain(Xp, yp, lab, tau=0.95, rounds=5):
    unl = np.setdiff1d(np.arange(len(yp)), lab)
    model = fit(Xp[lab], yp[lab])
    for _ in range(rounds):
        p = model.predict_proba(Xp[unl])
        keep = p.max(1) >= tau
        model = fit(np.vstack([Xp[lab], Xp[unl][keep]]), np.r_[yp[lab], p.argmax(1)[keep]])
    return model


def compare(seeds=10):
    (Xp, yp), (Xt, yt) = digits()
    labs = [stratified(yp, 2, s) for s in range(seeds)]
    out = {}
    for name, f in (("none", lambda lab: fit(Xp[lab], yp[lab])), ("plain", lambda lab: plain(Xp, yp, lab)),
                    ("balanced", lambda lab: balanced(Xp, yp, lab))):
        out[name] = round(float(np.mean([f(lab).score(Xt, yt) for lab in labs])), 3)
    return out


if __name__ == "__main__":
    print(compare())
