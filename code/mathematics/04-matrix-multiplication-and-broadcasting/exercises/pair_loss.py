"""Exercise 8: the buggy loss is the mean over all pairs, and it splits into three parts."""
import numpy as np

rng = np.random.default_rng(5)
n = 200
x = rng.uniform(-1, 1, size=n)
y = 3.0 * x + 0.5 + 0.3 * rng.normal(size=n)
X = np.column_stack([x, np.ones(n)])


def parts(w):
    p = X @ w
    bug = ((p[:, None] - y) ** 2).mean()
    return bug, p.var(), y.var(), (p.mean() - y.mean()) ** 2


for w in ([3.0, 0.5], [0.0, 0.5], [0.0, y.mean()]):
    bug, vp, vy, gap = parts(np.array(w))
    print(f"w = {np.round(w, 4)}: buggy {bug:.4f} = {vp:.4f} + {vy:.4f} + {gap:.4f} -> {vp + vy + gap:.4f}")
print("var(y):", y.var().round(4))
print("exact minimum of the buggy loss:", y.var().round(4), "at slope 0, intercept", y.mean().round(4))
