"""Exercise 8: fitted Q-iteration on the chain with a third feature, 0.9 to the power of the distance to the right
end, against the straight line."""
import numpy as np
from _load import load

ns = load("s12_linear.py")
S, P, R = ns["S"], *ns["chain"]()
q_star = np.zeros((S, 2))
for _ in range(2000):
    q_star = R + ns["GAMMA"] * P @ q_star.max(1)
x = np.arange(S)
line = np.stack([np.ones(S), x / (S - 1)], 1)
curve = np.stack([np.ones(S), x / (S - 1), 0.9 ** (S - 1 - x)], 1)
for name, F in (("straight line", line), ("line + 0.9^distance", curve)):
    best = F @ np.linalg.lstsq(F, q_star, rcond=None)[0]
    out = []
    for N in (10, 100, 1000):
        runs = [ns["fitted_q"](P, R, N, F, seed) for seed in range(20)]
        out.append(f"N = {N}: error {np.mean([np.abs(q - q_star).max() for q in runs]):.3f}")
    print(f"{name}: best fit misses Q* by {np.abs(best - q_star).max():.3f}; " + "; ".join(out))
