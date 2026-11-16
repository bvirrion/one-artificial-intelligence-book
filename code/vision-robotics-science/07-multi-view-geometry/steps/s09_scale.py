"""Double the scene and the distance between the cameras: the pixels do not change, so
nothing computed from them can tell the two scenes apart. The eight-point algorithm gives
t of length 1."""
import numpy as np
from geometry import centre, eight_point, normalised, two_views

small, large = two_views(), two_views(scale=2.0)
step = [np.linalg.norm(centre(v.cams[1]) - centre(v.cams[0])) for v in (small, large)]
print(f"step between the cameras: {step[0]:.2f} m and {step[1]:.2f} m")
print(f"largest pixel difference between the two scenes:"
      f" {np.abs(small.uv1 - large.uv1).max():.1e},"
      f" {np.abs(small.uv2 - large.uv2).max():.1e}")
E = [eight_point(normalised(v.uv1), normalised(v.uv2)) for v in (small, large)]
print(f"the two estimates of E differ by {np.abs(E[0] - E[1]).max():.1e}")
