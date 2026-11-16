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


rng = np.random.default_rng(8)
users = rng.choice(world.n_users, N, p=world.activity / world.activity.sum())
policy = softmax(scores(X, Y, users))
shown = np.minimum((policy.cumsum(axis=1) < rng.random((N, 1))).sum(axis=1),
                   world.n_items - 1)
propensity = policy[np.arange(N), shown]  # logged with the impression
click = world.show(users, shown[:, None], day=START, seed=80)["click"][:, 0]
print(f"{N:,} impressions of the featured slot, click rate {click.mean():.4f}")
print(f"shown the model's top item: {(shown == policy.argmax(axis=1)).mean():.3f}")
q = np.quantile(propensity, [0.0, 0.1, 0.5, 0.9, 1.0])
print("propensity quantiles 0, 10, 50, 90, 100 %: " + " ".join(f"{v:.4f}" for v in q))
live = (world.launch <= START).sum()
print(f"largest weight 1 / propensity: {1 / propensity.min():,.0f}; "
      f"an explored item under epsilon 0.05: {live / 0.05:,.0f}")
