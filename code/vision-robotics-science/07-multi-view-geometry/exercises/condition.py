"""Exercise 6: how well posed the eight-point equations are: the ratio of the largest
singular value of A to its second smallest (the smallest is the noise, the second smallest
is what keeps the solution apart from its neighbours), for raw pixels, centred pixels and
Hartley's."""
import _load  # noqa: F401
import numpy as np
from geometry import design, homogeneous, normaliser, two_views

v = two_views()


def ratio(T1, T2):
    a, b = ((homogeneous(uv) @ T.T)[:, :2] for uv, T in ((v.uv1, T1), (v.uv2, T2)))
    s = np.linalg.svd(design(a, b), compute_uv=False)
    return s[0] / s[-2]


def centred(uv):
    c = uv.mean(0)
    return np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1]])


print(f"raw pixels: {ratio(np.eye(3), np.eye(3)):.1e}")
print(f"centred only: {ratio(centred(v.uv1), centred(v.uv2)):.1e}")
print(f"centred and scaled (Hartley): {ratio(normaliser(v.uv1), normaliser(v.uv2)):.1e}")
