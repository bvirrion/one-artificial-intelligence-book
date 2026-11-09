import numpy as np
from s01_curve import digits
from s08_active import random_order, run
from sklearn.ensemble import RandomForestClassifier


def entropy(model, X, rng, Xl, yl):
    p = model.predict_proba(X)
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def margin(model, X, rng, Xl, yl):
    p = np.sort(model.predict_proba(X), 1)
    return -(p[:, -1] - p[:, -2])  # a small gap between the top two classes scores high


def committee(model, X, rng, Xl, yl):
    """Query by committee: the 25 trees of a forest fitted to the labels vote; score by the entropy of the votes."""
    forest = RandomForestClassifier(25, random_state=0).fit(Xl, yl)
    votes = np.stack([tree.predict(X) for tree in forest.estimators_])
    share = np.stack([(votes == k).mean(0) for k in range(len(forest.classes_))], 1)
    return -(share * np.log(np.clip(share, 1e-12, 1))).sum(1)


if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    show = (10, 20, 40, 60, 100, 150)
    print("labels:       " + "".join(f"{n:8d}" for n in show))
    for name, score in (("random", random_order), ("entropy", entropy), ("margin", margin), ("committee", committee)):
        curves = np.array([[a for n, a in run(Xp, yp, Xt, yt, score, s)[0] if n in show] for s in range(10)])
        print(f"{name:10s} mean" + "".join(f"{v:8.3f}" for v in curves.mean(0)))
