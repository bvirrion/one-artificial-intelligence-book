"""The same data with each column centred and scaled to standard deviation 1."""
import numpy as np
from s06_least_squares import run
from s07_units import people

x, y = people()
mean, sd = x[:, 1:].mean(axis=0), x[:, 1:].std(axis=0)
z = np.column_stack([np.ones(len(y)), (x[:, 1:] - mean) / sd])
curvatures, steps, v = run(z, y, 20_000)
print(f"curvatures {np.round(curvatures, 4)}   k = {curvatures[-1] / curvatures[0]:.3f}   converged in {steps} steps")
slopes = v[1:] / sd
w = np.concatenate([[v[0] - slopes @ mean], slopes])
print(f"back in metres and grams: w = {np.round(w, 4)}")
print(f"lstsq on the raw columns:  w = {np.round(np.linalg.lstsq(x, y, rcond=None)[0], 4)}")
