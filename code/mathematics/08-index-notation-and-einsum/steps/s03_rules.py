"""The rules, one line each: a letter left out of the output is summed."""
import numpy as np

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
u = np.array([1.0, 10.0])
v = np.array([1.0, 2.0, 3.0])

print("trace     'ii->':   ", np.einsum("ii->", A), " np.trace:", np.trace(A))
print("diagonal  'ii->i':  ", np.einsum("ii->i", A))
print("transpose 'ij->ji':\n", np.einsum("ij->ji", A))
print("sum axis  'ij->j':  ", np.einsum("ij->j", A), " A.sum(0):", A.sum(0))
print("sum all   'ij->':   ", np.einsum("ij->", A))
print("outer     'i,j->ij':\n", np.einsum("i,j->ij", u, v))
print("no arrow  'ij,jk':  shape", np.einsum("ij,jk", A, A).shape, "(letters left once, in order)")
print("no arrow  'ij,jh':  equal to A @ A?", np.array_equal(np.einsum("ij,jh", A, A), A @ A))
