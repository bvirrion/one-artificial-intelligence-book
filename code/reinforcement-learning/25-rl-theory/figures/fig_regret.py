"""Cumulative regret against episodes on the river: epsilon-greedy Q-learning, UCBVI with the paper's Hoeffding bonus
and with it scaled down, and UCBVI with the Bernstein bonus."""
import numpy as np
from common import load, write_rows

ns = load("s09_bernstein")
P, R = ns["river"]()
H, K = 20, 10_000
curves = {"epsgreedy": ns["q_learning"](P, R, H, K)[0], "hoeffding": ns["ucbvi"](P, R, H, K)[0],
          "scaled": ns["ucbvi"](P, R, H, K, scale=0.01)[0], "tiny": ns["ucbvi"](P, R, H, K, scale=0.001)[0],
          "bernstein": ns["ucbvi_bf"](P, R, H, K)}
total = {k: np.cumsum(v) for k, v in curves.items()}
grid = np.unique(np.logspace(0, 4, 41).round().astype(int))
write_rows("regret.csv", ["episode", *total], [[int(t), *(total[k][t - 1] for k in total)] for t in grid])
print("after 10,000 episodes: " + ", ".join(f"{k} {v[-1]:,.0f}" for k, v in total.items()))
