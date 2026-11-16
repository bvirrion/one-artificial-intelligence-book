"""The controller from models: a contact point from the block's geometry, the hand brought
there over the block, and the push planned by MPC on the block's sliding model."""
import acceptance
import numpy as np

r = acceptance.result("controller")
lo, hi = acceptance.wilson(r.success.sum(), len(r.success))
print(f"controller: {r.success.sum()} of 100 succeed, interval {lo:.0%} to {hi:.0%}")
print(f"time to the mark: median {np.median(r.time):.1f} s, slowest {r.time.max():.1f} s")
print(f"final distance from the mark: median {np.median(r.error) * 1000:.1f} mm, "
      f"largest {r.error.max() * 1000:.1f} mm")
