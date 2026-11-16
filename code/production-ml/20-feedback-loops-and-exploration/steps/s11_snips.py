"""Logging the propensity of every impression in the featured slot (chapter 20)."""
import numpy as np
from loopshop import START, model, world

X, Y = model()  # the shop's model on day 60, from the organic log
TAU, N = 0.1, 20_000  # the softmax temperature; impressions logged


def scores(X, Y, users):
    s = X[users] @ Y.T
    s[:, world.launch > START] = -np.inf
    return s


def softmax(s, tau=TAU):
    """The logging policy: each item with chance proportional to exp(score / tau)."""
    z = np.exp((s - s.max(axis=1, keepdims=True)) / tau)
    return z / z.sum(axis=1, keepdims=True)


def log(seed):
    """One logged day: users, the item each was shown, its propensity, the click."""
    rng = np.random.default_rng(seed)
    users = rng.choice(world.n_users, N, p=world.activity / world.activity.sum())
    policy = softmax(scores(X, Y, users))
    shown = np.minimum((policy.cumsum(axis=1) < rng.random((N, 1))).sum(axis=1),
                       world.n_items - 1)
    click = world.show(users, shown[:, None], day=START, seed=seed)["click"][:, 0]
    return users, shown, policy[np.arange(N), shown], click


X2, Y2 = model(f=32, reg=20.0)  # a new model, to be judged before it ships
rows = []
for seed in range(20):
    users, shown, propensity, click = log(100 + seed)
    target = scores(X2, Y2, users).argmax(axis=1)
    w = (target == shown) / propensity
    truth = world.show(users, target[:, None], day=START, seed=500 + seed)["click"]
    rows.append((np.mean(w * click), np.sum(w * click) / np.sum(w), w.mean(),
                 truth.mean()))
rows = np.array(rows)
print("20 logged days, target: top item, 32 factors;   IPS   SNIPS   truth")
for seed, (ips, snips, _, truth) in enumerate(rows):
    print(f"seed {seed:2d} {ips:.4f} {snips:.4f} {truth:.4f}")
print("            mean      sd    min    max")
for name, col in (("IPS", 0), ("SNIPS", 1), ("truth", 3), ("mean weight", 2)):
    v = rows[:, col]
    print(f"  {name:11s} {v.mean():.4f} {v.std():.4f} {v.min():.4f} {v.max():.4f}")
