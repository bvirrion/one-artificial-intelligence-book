"""Exercise 4: calibration from views that all face the camera, and from tilted ones."""
import warnings

import numpy as np
from _load import load

warnings.simplefilter("ignore", RuntimeWarning)
for tilt in (0.0, 0.02, 0.1, 0.3, 0.6):
    s = load("s11_calibrate.py")
    s["rng"] = np.random.default_rng(0)
    s["make_views"].__globals__["rng"] = s["rng"]
    views = s["make_views"](8, tilt=tilt)
    K0 = s["closed_form"]([s["homography"](s["BOARD"][:, :2], uv) for uv in views])
    print(f"tilt up to {np.degrees(tilt):4.1f} degrees: closed form fx {K0[0, 0]:8.2f}"
          f" fy {K0[1, 1]:8.2f} cx {K0[0, 2]:8.2f} cy {K0[1, 2]:8.2f}")
