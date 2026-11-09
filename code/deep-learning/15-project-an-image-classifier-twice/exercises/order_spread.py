"""PyTorch's own shuffling against the shared plan, over 20 seeds: is the 0.73-point accuracy gap real?"""
import numpy as np
from twin_steps import load

run = load("s11_attribution", until="\nCASES = ")
gaps = np.array([run["gap"](seed, own_order=True) for seed in range(20)])
for name, column, scale in (("loss", 0, 1), ("accuracy, points", 1, 100)):
    values = scale * gaps[:, column]
    error = values.std(ddof=1) / np.sqrt(len(values))
    print(f"{name:17s} mean {values.mean():+.4f}   spread {values.std(ddof=1):.4f}   "
          f"standard error {error:.4f}   ratio {values.mean() / error:+.2f}")
