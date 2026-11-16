"""Two views of one scene: 50 points 4 to 8 m ahead, a camera, and a second one half a
metre to its right, turned to the same point; their pixels with noise of 0.5 pixel."""
import numpy as np
from geometry import centre, two_views

v = two_views()
print(f"{len(v.points)} points; camera 2 at {np.round(centre(v.cams[1]), 2).tolist()}")
for i in range(3):
    print(f"point {i} {np.round(v.points[i], 2).tolist()}:"
          f" view 1 {np.round(v.uv1[i], 1).tolist()},"
          f" view 2 {np.round(v.uv2[i], 1).tolist()}")
d = v.uv1 - v.uv2
print(f"horizontal shift between the views: {d[:, 0].min():.1f} to {d[:, 0].max():.1f}"
      f" pixels;"
      f" vertical {np.abs(d[:, 1]).max():.1f} at most")
