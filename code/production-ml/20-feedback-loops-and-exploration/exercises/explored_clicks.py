"""Exercise 8: the only part of the loop's log that can judge another model."""
import numpy as np
from loopkit import STEPS  # noqa: F401  (puts the steps on the path)
from loopshop import N_ITEMS, N_USERS, NIGHTS, START, loop, model, world
from sklearn.metrics import roc_auc_score

run = loop(eps=0.05)
day = START + NIGHTS - 1
bought = np.zeros((N_USERS, N_ITEMS), dtype=bool)  # before the last night
for users, slates, purchase in zip(run["users"][:-1], run["slates"][:-1],
                                   run["purchase"][:-1], strict=True):
    u, k = np.nonzero(purchase)
    bought[users[u], slates[u, k]] = True
users, slates, click = run["users"][-1], run["slates"][-1], run["click"][-1]


def scores(X, Y):
    s = X[users] @ Y.T
    s[:, world.launch > day] = -np.inf
    s[bought[users]] = -np.inf
    return s


top = np.argsort(-scores(run["X"], run["Y"]), axis=1, kind="stable")[:, :10]
explored = ~(top[:, None, :] == slates[:, :, None]).any(axis=2)  # not the model's pick
u, k = np.nonzero(explored)
print(f"last night: {click.sum():,} clicks; {explored.sum():,} explored impressions, "
      f"{click[explored].sum():,} of them clicked")
print("model                          recall at 10, all clicks   AUC, explored slots")
for name, (X, Y) in (("the loop's own", (run["X"], run["Y"])),
                     ("never retrained, days 0-59", model()),
                     ("organic views, days 0-119", model(days=day + 1))):
    s = scores(X, Y)
    best = np.argsort(-s, axis=1, kind="stable")[:, :10]
    cu, ck = np.nonzero(click)
    recall = (best[cu] == slates[cu, ck][:, None]).any(axis=1).mean()
    auc = roc_auc_score(click[u, k], np.sum(X[users[u]] * Y[slates[u, k]], axis=1))
    print(f"  {name:28s} {recall:24.3f} {auc:21.3f}")
