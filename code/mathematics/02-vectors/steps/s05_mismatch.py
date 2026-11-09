import numpy as np


def dot(a, b):
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += x * y
    return total


a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, -5.0, 6.0])
print("by loop:", dot(a, b))
print("a @ b:", a @ b)
print("a * b:", a * b)
print("a @ a is the squared norm:", a @ a, np.linalg.norm(a) ** 2)

c = np.array([1.0, 2.0])
print("a * 2:", a * 2)
print("a @ c:", a @ c)
