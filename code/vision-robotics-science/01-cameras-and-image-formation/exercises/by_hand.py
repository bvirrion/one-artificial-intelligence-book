"""Exercise 2: one point through K by hand, in front of the camera and behind it."""
import numpy as np

K = np.array([[56.0, 0.0, 32.0], [0.0, 56.0, 32.0], [0.0, 0.0, 1.0]])
for point in ((0.1, -0.2, 2.0), (0.1, -0.2, -2.0)):
    h = K @ np.array(point)
    print(f"{point}: K X = {h.round(2).tolist()}, pixel ({h[0] / h[2]:.1f}, {h[1] / h[2]:.1f})")
