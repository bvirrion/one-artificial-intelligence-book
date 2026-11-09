"""The dot product, written as the sum it is."""
import numpy as np

a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, -5.0, 6.0])

total = 0.0
for i in range(3):
    total += a[i] * b[i]
print("loop: ", total)
print("a @ b:", a @ b)
print("einsum:", np.einsum("i,i->", a, b))

A = np.arange(6.0).reshape(2, 3)
B = np.arange(12.0).reshape(3, 4)

y = np.zeros(2)
for i in range(2):
    for j in range(3):
        y[i] += A[i, j] * b[j]
assert np.array_equal(y, np.einsum("ij,j->i", A, b))
assert np.array_equal(y, A @ b)
print("matrix times vector:", y)

C = np.zeros((2, 4))
for i in range(2):
    for j in range(3):
        for k in range(4):
            C[i, k] += A[i, j] * B[j, k]
assert np.array_equal(C, np.einsum("ij,jk->ik", A, B))
assert np.array_equal(C, A @ B)
print("matrix times matrix:", C.shape)
print(C)
