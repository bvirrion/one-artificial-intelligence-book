"""The value along the chain: V*, the best straight line through Q*, and fitted Q-iteration with a straight line."""
import numpy as np
from common import load, write_rows

ns = load("s12_linear")
S = ns["S"]
P, R = ns["chain"]()
q_star = np.zeros((S, 2))
for _ in range(2000):
    q_star = R + ns["GAMMA"] * P @ q_star.max(1)
line = np.stack([np.ones(S), np.arange(S) / (S - 1)], 1)
best = line @ np.linalg.lstsq(line, q_star, rcond=None)[0]
fitted = ns["fitted_q"](P, R, 1000, line, seed=0)
write_rows("linear.csv", ["state", "vstar", "best", "fitted"],
           [[s, q_star[s].max(), best[s].max(), fitted[s].max()] for s in range(S)])
print(f"V* at the ends {q_star[0].max():.3f} and {q_star[-1].max():.3f}; fitted line at the ends "
      f"{fitted[0].max():.3f} and {fitted[-1].max():.3f}")
