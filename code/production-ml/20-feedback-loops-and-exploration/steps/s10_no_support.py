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


def shortlist(s, k=20):
    """Only the k best-scored items keep their score; the rest can never be drawn."""
    kth = np.sort(s, axis=1)[:, -k][:, None]
    return np.where(s >= kth, s, -np.inf)


rng = np.random.default_rng(8)
users = rng.choice(world.n_users, N, p=world.activity / world.activity.sum())
policy = softmax(shortlist(scores(X, Y, users)))
shown = np.minimum((policy.cumsum(axis=1) < rng.random((N, 1))).sum(axis=1),
                   world.n_items - 1)
propensity = policy[np.arange(N), shown]  # logged with the impression
click = world.show(users, shown[:, None], day=START, seed=80)["click"][:, 0]


def ips(target, propensity=propensity):
    """The click rate the target policy would get, from the logged impressions."""
    return np.mean((target == shown) / propensity * click)


def truth(target):
    """The clicks the target policy gets, by running it in the simulator."""
    return world.show(users, target[:, None], day=START, seed=90)["click"][:, 0]


X2, Y2 = model(f=32, reg=20.0)  # a new model, to be judged before it ships
targets = {"top item, current model": policy.argmax(axis=1),
           "top item, 32 factors": scores(X2, Y2, users).argmax(axis=1)}
print(f"the logging policy's own click rate: {click.mean():.4f}")
print("target policy                  matches       IPS     truth")
for name, target in targets.items():
    print(f"  {name:28s} {(target == shown).sum():7,d} {ips(target):9.4f} "
          f"{truth(target).mean():9.4f}")
views = np.bincount(world.log(days=START).item, minlength=world.n_items)
s = scores(X, Y, users)
s[:, np.argsort(-views)[:world.n_items // 10]] = -np.inf  # no popular item
tail = s.argmax(axis=1)  # a policy that features the long tail
support = policy[np.arange(N), tail] > 0
print(f"top item outside the popular tenth: matches {(tail == shown).sum():,}, "
      f"IPS {ips(tail):.4f}, truth {truth(tail).mean():.4f}")
print(f"  logging propensity above 0 for {support.mean():.3f} of users; truth "
      f"there {truth(tail)[support].mean():.4f}, "
      f"elsewhere {truth(tail)[~support].mean():.4f}")
