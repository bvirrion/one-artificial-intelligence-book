"""Exercise 4: a non-uniform action prior is a reward of alpha log prior: the same policy both ways."""
import numpy as np
from _load import load

ns = load("s06_ice.py")
P, R, start, goal = ns["grid"]()
prior = np.array([0.1, 0.4, 0.4, 0.1])  # up, right, down, left
alpha, T = 0.5, 6
V, with_prior = np.zeros(len(P)), []
for _ in range(T):
    Q = R + P @ V
    V = alpha * ns["logsumexp"](Q / alpha + np.log(prior), 1)  # beta(s) = sum_a prior(a) beta(s, a)
    with_prior.append(prior * np.exp((Q - V[:, None]) / alpha))
shifted = ns["soft_vi"](P, R + alpha * np.log(prior), T, alpha)[1]
gap = max(np.abs(a - b).max() for a, b in zip(with_prior[::-1], shifted, strict=True))
print(f"largest difference between the prior and the shifted reward: {gap:.1e}")
uniform = ns["soft_vi"](P, R, T, alpha)[1][0][start]
print(f"first move with the prior {np.round(with_prior[-1][start], 3)}; uniform {np.round(uniform, 3)}")
