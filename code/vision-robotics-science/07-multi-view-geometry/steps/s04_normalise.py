"""The eight-point algorithm on noisy pixels, for the fundamental matrix F (x2^T F
x1 = 0 in pixels): without and with Hartley's normalisation, scored by the distance
of each point to its epipolar line, on the 50 matches and on 50 new points of the
same scene."""
import numpy as np
from geometry import eight_point, epipolar_error, two_views

v, new = two_views(), two_views(seed=1)
big = np.abs(v.uv1).max()
print(f"pixel coordinates up to {big:.0f}: the equations mix terms of size"
      f" {big ** 2:.0e} and 1")
for normalise in (False, True):
    F = eight_point(v.uv1, v.uv2, normalise)
    fit, test = epipolar_error(F, v.uv1, v.uv2), epipolar_error(F, new.uv1, new.uv2)
    print(f"normalised {str(normalise):>5}: epipolar error {fit.mean():.2f} pixels"
          f" on the matches, {test.mean():.2f} on new points")
