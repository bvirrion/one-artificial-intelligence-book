import numpy as np
from s01_one_tree import table
from s03_bagging import bag
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


def oob_score(fitted, drawn, Xa, ya):
    """Score each training row using only the trees whose bootstrap sample did not draw it."""
    votes, counts = np.zeros(len(ya)), np.zeros(len(ya))
    for tree, rows in zip(fitted, drawn, strict=True):
        out = np.ones(len(ya), bool)
        out[rows] = False
        votes[out] += tree.predict(Xa[out])
        counts[out] += 1
    seen = counts > 0
    return np.mean((votes[seen] / counts[seen] > 0.5) == ya[seen]), seen.mean()


if __name__ == "__main__":
    Xa, Xb, ya, yb = table()
    fitted, drawn = bag(Xa, ya, 100, max_features=4)
    oob, covered = oob_score(fitted, drawn, Xa, ya)
    forest = RandomForestClassifier(n_estimators=100, max_features=4, random_state=0)
    cv = cross_val_score(forest, Xa, ya, cv=5)
    print(f"out-of-bag {oob:.3f} (rows with at least one out-of-bag tree {covered:.3f})")
    print(f"5-fold CV  {cv.mean():.3f} (five forests fitted)")
    print(f"test       {np.mean((np.mean([t.predict(Xb) for t in fitted], axis=0) > 0.5) == yb):.3f}")
