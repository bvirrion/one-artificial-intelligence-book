import numpy as np

a = np.array([1.5, 2.0, -3.0])
b = np.array([10.0, 20.0, 30.0])
print("a:", a, "shape", a.shape, "dtype", a.dtype)
print("a + b:", a + b)
print("a * b:", a * b)
print("2 * a:", 2 * a)
print("a ** 2:", a**2)
print("a[0], a[-1], a[1:]:", a[0], a[-1], a[1:])

grid = np.array([[1, 2, 3], [4, 5, 6]])
print("grid:", grid.shape, grid.dtype)
print("grid[1, 2], grid[0]:", grid[1, 2], grid[0])
print("sums:", grid.sum(), grid.sum(axis=0), grid.sum(axis=1))
print("made:", np.arange(1, 6), np.zeros(3), np.ones(2, dtype=np.int8))

print("a * 2 is a new array; a is still", a)
k = np.array([1, 2, 3])
k[0] = 1.9
print("1.9 stored in an integer array:", k)
