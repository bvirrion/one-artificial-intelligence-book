"""Exercise 4: the singular values of skew(t) R for random rotations and |t| = 1, and of
the same matrix scaled to unit Frobenius norm."""
import _load  # noqa: F401
import numpy as np
from geometry import essential, skew
from scipy.spatial.transform import Rotation

rng = np.random.default_rng(0)
for _ in range(3):
    t = rng.normal(size=3)
    t /= np.linalg.norm(t)
    E = essential(Rotation.random(random_state=rng).as_matrix(), t)
    print(f"singular values {np.round(np.linalg.svd(E)[1], 6).tolist()};"
          f" unit norm {np.round(np.linalg.svd(E / np.linalg.norm(E))[1], 4).tolist()}")
print(f"skew(t) alone: {np.round(np.linalg.svd(skew(t))[1], 6).tolist()}")
