"""Exercise 7: the variance of IPS, from the formula and over logged days."""
import numpy as np
from lab.recsim import CLICK_A, CLICK_B
from loopkit import upto

s11 = upto("s11_snips", "rows = []")
est, predicted, trimmed, share = [], [], [], []
for seed in range(20):
    users, shown, propensity, click = s11.log(100 + seed)
    s = s11.scores(s11.X, s11.Y, users)
    pi0 = s11.softmax(s)  # the logging policy
    target = s11.scores(s11.X2, s11.Y2, users).argmax(axis=1)
    p = 1 / (1 + np.exp(-(CLICK_A + CLICK_B * s11.world.affinity(
        users, target[:, None], s11.START)[:, 0])))  # the true click chance
    q = pi0[np.arange(s11.N), target]
    est.append(np.mean((target == shown) / propensity * click))
    predicted.append(np.sqrt((np.mean(p / q) - np.mean(p) ** 2) / s11.N))
    rare = q < 1e-3  # users for whom the logger almost never shows the target's item
    trimmed.append(np.sqrt((np.mean(np.where(rare, 0, p / q)) - np.mean(p) ** 2) / s11.N))
    share.append(np.sum(p[rare] / q[rare]) / np.sum(p / q))
print(f"IPS over 20 days: sd {np.std(est):.4f}")
print(f"formula sqrt((E[p / pi0] - V^2) / n): {np.mean(predicted):.4f}")
print(f"share of E[p / pi0] from users with pi0 below 0.001: {np.mean(share):.4f}")
print(f"formula without those users: {np.mean(trimmed):.4f}")
