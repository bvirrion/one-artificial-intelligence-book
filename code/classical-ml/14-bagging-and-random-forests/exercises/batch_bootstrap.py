"""Exercise 6: bootstrap whole batches, and leave whole batches out of bag."""
import numpy as np
from s07_grouped_oob import sensors
from sklearn.tree import DecisionTreeClassifier


def main(trees=100, seed=0):
    X, y, group = sensors(40)
    rng = np.random.default_rng(seed)
    batches = np.unique(group)
    votes, counts = np.zeros(len(y)), np.zeros(len(y))
    for t in range(trees):
        picked = rng.choice(batches, len(batches))  # batches with replacement
        rows = np.concatenate([np.flatnonzero(group == g) for g in picked])
        tree = DecisionTreeClassifier(max_features=3, random_state=t).fit(X[rows], y[rows])
        out = ~np.isin(group, picked)
        votes[out] += tree.predict(X[out])
        counts[out] += 1
    seen = counts > 0
    return float(np.mean((votes[seen] / counts[seen] > 0.5) == y[seen])), float(seen.mean())


if __name__ == "__main__":
    print(main())
