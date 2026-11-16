"""The controller's model is the nominal block's. A block 30 % heavier, or a table with half
as much friction again, without the integral action and with it."""
import acceptance
import numpy as np

for name, extra in (("without", {"ki": 0.0}), ("with", {})):
    for change in ({"mass": 1.3}, {"mu": 1.5}):
        r = acceptance.result("controller", **extra, **change)
        what = "block 30 % heavier" if "mass" in change else "friction x 1.5   "
        print(f"{name:7s} integral, {what}: {r.success.sum():3d} of 100 succeed, "
              f"final distance median {np.median(r.error) * 1000:4.1f} mm")
