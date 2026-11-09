import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit

table = make_rentals()
temp, weather, count = table["temp"], table["weather"], table["count"]
X = np.column_stack([np.ones_like(temp), temp, weather == 0, weather == 1, weather == 2]).astype(float)
print("columns", X.shape[1], " rank", np.linalg.matrix_rank(X))
print("lstsq  ", np.round(fit(X, count)).astype(int))
solved = np.linalg.solve(X.T @ X, X.T @ count)
print("solve  ", np.round(solved).astype(int))
print(f"largest gap between their predictions {np.abs(X @ fit(X, count) - X @ solved).max():.3f}")
