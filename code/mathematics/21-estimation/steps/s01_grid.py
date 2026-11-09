"""The likelihood of a coin's bias, on a grid of candidate values."""
import numpy as np

heads, n = 7, 10
p = np.linspace(0, 1, 1001)
likelihood = p ** heads * (1 - p) ** (n - heads)
for value in (0.3, 0.5, 0.7, 0.9):
    print(f"L({value}) = {value ** heads * (1 - value) ** (n - heads):.6f}")
print(f"peak at p = {p[np.argmax(likelihood)]:.3f}")
print(f"area under the curve: {likelihood.sum() * (p[1] - p[0]):.6f}")
