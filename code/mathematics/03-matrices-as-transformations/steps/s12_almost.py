"""The same flat kind of map with decimal entries. Rounding hides it from the check."""
import numpy as np

M = np.array([[0.1, 0.7],
              [0.3, 2.1]])
print("det:", np.linalg.det(M))
print("by hand:", 0.1 * 2.1 - 0.7 * 0.3)
Minv = np.linalg.inv(M)
print("inv ran, largest entry:", np.abs(Minv).max())
print("Minv @ M =")
print(Minv @ M)
