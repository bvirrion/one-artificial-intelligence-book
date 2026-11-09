"""Two sizes for one letter: this one does raise."""
import numpy as np

A = np.zeros((2, 3))
B = np.zeros((4, 5))
print(np.einsum("ij,jk->ik", A, B))
