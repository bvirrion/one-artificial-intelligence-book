import numpy as np
from s01_curve import digits, fit
from s09_strategies import margin

COPIES = 10  # planted: every pool image appears ten times, as re-uploads of one file would


def pick(kind, model, X, cand, rng, k=20, radius=1.0):
    """A batch of k rows: at random, the top k by margin, or the top by margin skipping any row within
    `radius` of one already in the batch."""
    if kind == "random":
        return list(rng.choice(cand, k, replace=False))
    order = cand[np.argsort(-margin(model, X[cand], rng, None, None), kind="stable")]
    if kind == "top k":
        return list(order[:k])
    batch = []
    for i in order:
        if all(np.sum((X[i] - X[j]) ** 2) > radius**2 for j in batch):
            batch.append(i)
            if len(batch) == k:
                return batch


if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    X, y = np.repeat(Xp, COPIES, 0), np.repeat(yp, COPIES)
    print(f"pool of {len(y)} rows, each image {COPIES} times; batches of 20; test accuracy over 10 draws")
    print("method      labels:  30     70    110    170   distinct images per batch")
    for kind in ("random", "top k", "diverse"):
        curves, distinct = [], []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            chosen, curve = list(rng.choice(len(y), 10, replace=False)), []
            while len(chosen) < 170:
                cand = np.setdiff1d(np.arange(len(y)), chosen)
                batch = pick(kind, fit(X[chosen], y[chosen]), X, cand, rng)
                distinct.append(len(set(np.array(batch) // COPIES)))
                chosen += batch
                curve.append(fit(X[chosen], y[chosen]).score(Xt, yt))
            curves.append(curve)
        m = np.mean(curves, 0)
        print(f"{kind:8s}         {m[0]:.3f}  {m[2]:.3f}  {m[4]:.3f}  {m[7]:.3f}   {np.mean(distinct):.1f}")
