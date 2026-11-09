import numpy as np

# After normalising, a stump with weighted error eps leaves the exponential loss multiplied by
# Z(alpha) = (1 - eps) exp(-alpha) + eps exp(alpha). We compare the minimiser on a grid with the formula.
grid = np.linspace(0, 3, 300001)
print("  eps   grid minimiser   0.5 ln((1-eps)/eps)   Z at the minimum   2 sqrt(eps(1-eps))")
for eps in (0.1, 0.3, 0.45, 0.49):
    z = (1 - eps) * np.exp(-grid) + eps * np.exp(grid)
    i = int(np.argmin(z))
    formula, product = 0.5 * np.log((1 - eps) / eps), 2 * np.sqrt(eps * (1 - eps))
    print(f"{eps:5.2f} {grid[i]:15.5f} {formula:21.5f} {z[i]:18.5f} {product:20.5f}")
