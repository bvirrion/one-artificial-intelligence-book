"""An output letter dropped by mistake: it runs."""
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])

right = np.einsum("ij,jk->ik", A, B)
wrong = np.einsum("ij,jk->i", A, B)
print("'ij,jk->ik':\n", right)
print("'ij,jk->i':", wrong)
print("it is the rows of the product, added:", right.sum(axis=1))
