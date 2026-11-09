"""A sample mean that never settles."""
import numpy as np

rng = np.random.default_rng(11)
marks = (1_000, 10_000, 100_000, 1_000_000)
print("    rows   normal   Pareto 1.5   Pareto 0.9")
normal = rng.normal(1, 1, size=1_000_000)
mild = rng.pareto(1.5, size=1_000_000) + 1
wild = rng.pareto(0.9, size=1_000_000) + 1
for n in marks:
    print(f"{n:>8}  {normal[:n].mean():7.3f}  {mild[:n].mean():11.3f}  {wild[:n].mean():11.3f}")
print(f"the largest single value in the last column: {wild.max():.3g}, {wild.max() / wild.sum():.0%} of the total")
