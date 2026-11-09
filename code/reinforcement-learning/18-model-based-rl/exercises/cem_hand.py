"""Exercise 2: two rounds of the cross-entropy method by hand on f(x) = -(x - 1)^2."""
import numpy as np


def f(x):
    return -(x - 1) ** 2


x = np.array([-1.5, -0.5, 0.2, 0.8, 1.1, 1.9])
print("round 1 scores:", " ".join(f"{v:+.2f}" for v in f(x)))
elites = np.sort(x[np.argsort(f(x))[-3:]])
mean, std = elites.mean(), elites.std()
print(f"elites {elites}; new mean {mean:.3f}, new std {std:.3f}")
z = np.array([-1.0, 0.0, 1.0, 2.0, -0.5, 0.5])
x2 = mean + std * z
print("round 2 samples:", " ".join(f"{v:.3f}" for v in x2))
elites2 = np.sort(x2[np.argsort(f(x2))[-3:]])
print(f"elites {np.round(elites2, 3)}; new mean {elites2.mean():.3f}, new std {elites2.std():.3f}")
seen = np.concatenate([x, x2])
print(f"best of the 12 samples: {seen[f(seen).argmax()]:.3f}, f = {f(seen).max():+.3f}; the final mean: "
      f"{elites2.mean():.3f}, f = {f(elites2.mean()):+.3f}")
