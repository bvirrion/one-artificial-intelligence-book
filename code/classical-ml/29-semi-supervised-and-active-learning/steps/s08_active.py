import numpy as np
from s01_curve import digits, fit


def random_order(model, X, rng, Xl, yl):
    return rng.random(len(X))


def least_confident(model, X, rng, Xl, yl):
    return 1 - model.predict_proba(X).max(1)


def run(Xp, yp, Xt, yt, score, seed, start=10, budget=150, batch=5, stop=2.0):
    """Pool-based active learning: start from `start` random labels; each round, fit, then ask for the labels
    of the `batch` pool rows with the highest score, until the budget is spent or the test accuracy reaches
    `stop`. Returns (labels, test accuracy) per round, and the rows."""
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(len(yp), start, replace=False))
    curve = []
    while True:
        model = fit(Xp[chosen], yp[chosen])
        curve.append((len(chosen), model.score(Xt, yt)))
        if len(chosen) >= budget or curve[-1][1] >= stop:
            return curve, chosen
        cand = np.setdiff1d(np.arange(len(yp)), chosen)
        chosen += list(cand[np.argsort(-score(model, Xp[cand], rng, Xp[chosen], yp[chosen]), kind="stable")[:batch]])


if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    show = (10, 20, 40, 60, 100, 150)
    print("labels:            " + "".join(f"{n:9d}" for n in show))
    for name, score in (("random", random_order), ("least confident", least_confident)):
        curves = np.array([[a for n, a in run(Xp, yp, Xt, yt, score, s)[0] if n in show] for s in range(10)])
        print(f"{name:16s} mean" + "".join(f"{v:9.3f}" for v in curves.mean(0)))
        print(f"{'':16s}   sd" + "".join(f"{v:9.3f}" for v in curves.std(0)))
