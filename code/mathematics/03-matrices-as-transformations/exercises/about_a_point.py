"""Exercise 6: rotation about a point is not a linear map, but it is close to one."""
import numpy as np

R = np.array([[0.0, -1.0], [1.0, 0.0]])
c = np.array([3.0, 5.0])


def about_c(p):
    return R @ (p - c) + c


print("f(0) =", about_c(np.zeros(2)))
print("f(c) =", about_c(c))
print("f((1, 0)) =", about_c(np.array([1.0, 0.0])))
a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
print("f(a + b) =", about_c(a + b), " f(a) + f(b) =", about_c(a) + about_c(b))
