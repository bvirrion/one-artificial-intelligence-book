"""A recommender retrained every night on the clicks it caused (chapter 20)."""
import numpy as np
from loopshop import N_ITEMS, NIGHTS, START, THETA, loop, model, world

greedy = loop()  # sixty nights, cached after the first run
day = START + NIGHTS - 1
shown = np.zeros(N_ITEMS, dtype=bool)
shown[np.unique(greedy["slates"])] = True
utility = world.utility(np.arange(world.n_users), np.arange(N_ITEMS), day)
utility[:, world.launch > day] = 0.0
best = np.argsort(-utility, axis=1)[:, :10]  # each user's ten best items, by the truth
print(f"items never shown in {NIGHTS} nights: {(~shown).sum():,} of {N_ITEMS:,}")
print(f"users' ten best items that were never shown: {(~shown[best]).mean():.3f}")
print(f"never-shown items among some user's ten best: "
      f"{np.unique(best[~shown[best]]).size:,}")

bought = np.zeros(utility.shape, dtype=bool)  # bought before the last night
for users, slates, purchase in zip(greedy["users"][:-1], greedy["slates"][:-1],
                                   greedy["purchase"][:-1], strict=True):
    u, k = np.nonzero(purchase)
    bought[users[u], slates[u, k]] = True
users, slates = greedy["users"][-1], greedy["slates"][-1]
left = np.where(bought[users], 0.0, utility[users])
best_value = (np.sort(left, axis=1)[:, ::-1][:, :10] * THETA).sum(axis=1).mean()


def offline_and_true(X, Y):
    """Recall at 10 of the last night's clicks, and the true value of the slates
    the model would have shown that night, as a share of the best."""
    s = X[users] @ Y.T
    s[:, world.launch > day] = -np.inf
    s[bought[users]] = -np.inf
    top = np.argsort(-s, axis=1, kind="stable")[:, :10]
    u, k = np.nonzero(greedy["click"][-1])
    recall = (top[u] == slates[u, k][:, None]).any(axis=1).mean()
    value = (np.take_along_axis(left, top, axis=1) * THETA).sum(axis=1).mean()
    return recall, value / best_value


print("model                               recall of last night's clicks   true value")
for name, (X, Y) in (("the loop's, on its own clicks", (greedy["X"], greedy["Y"])),
                     ("never retrained, days 0-59", model()),
                     ("organic views, days 0-119", model(days=day + 1))):
    recall, value = offline_and_true(X, Y)
    print(f"  {name:33s} {recall:30.3f} {value:12.3f}")
