"""Variance, by the definition and by the shortcut."""
import numpy as np
import torch

rng = np.random.default_rng(4)
x = rng.integers(1, 7, size=1_000_000).astype(float)
definition = ((x - x.mean()) ** 2).mean()
shortcut = (x ** 2).mean() - x.mean() ** 2
print(f"definition {definition:.4f}   shortcut {shortcut:.4f}   exact 35/12 = {35 / 12:.4f}")
print(f"standard deviation: {definition ** 0.5:.4f}")
small = np.array([1.0, 2.0, 3.0, 4.0])
print("np.var on four numbers:", small.var(), " with ddof=1:", small.var(ddof=1))
print("torch.var on the same four:", torch.from_numpy(small).var().item())
