"""What a matrix does to the two axis vectors."""
import numpy as np

M = np.array([[2.0, 1.0],
              [0.0, 1.5]])
e1 = np.array([1.0, 0.0])
e2 = np.array([0.0, 1.0])

print("M @ e1 =", M @ e1, " first column: ", M[:, 0])
print("M @ e2 =", M @ e2, " second column:", M[:, 1])

v = np.array([3.0, 2.0])
print("M @ v           =", M @ v)
print("3 col1 + 2 col2 =", 3 * M[:, 0] + 2 * M[:, 1])
