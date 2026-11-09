"""Shapes that combine and shapes that do not, by the same rule."""
import numpy as np

a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(a + 10)
print(a + np.array([10.0, 20.0, 30.0]))
print(a + np.array([[10.0], [20.0]]))

for x, y in [((2, 3), ()), ((2, 3), (3,)), ((2, 3), (2, 1)), ((5, 1, 3), (4, 1)),
             ((4, 4), (4, 1)), ((1000, 1), (1000,)), ((2, 3), (2,)), ((3, 2), (3,))]:
    try:
        print(f"{str(x):<12}{str(y):<10}-> {np.broadcast_shapes(x, y)}")
    except ValueError:
        print(f"{str(x):<12}{str(y):<10}-> error")
