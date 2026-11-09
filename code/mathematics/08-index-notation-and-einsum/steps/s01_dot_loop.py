"""The dot product, written as the sum it is."""
import numpy as np

a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, -5.0, 6.0])

total = 0.0
for i in range(3):
    total += a[i] * b[i]
print("loop: ", total)
print("a @ b:", a @ b)
