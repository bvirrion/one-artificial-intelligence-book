"""The largest float32 logit whose exp is finite, found by bisection, against log of float32's
largest finite value: where s05's softmax without its max starts to return NaN."""
import numpy as np

lo, hi = np.float32(80.0), np.float32(100.0)
with np.errstate(over="ignore"):
    while np.nextafter(lo, hi) < hi:
        mid = np.float32((lo + hi) / 2)
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if np.isfinite(np.exp(mid)) else (lo, mid)
print(f"largest finite exp at x = {lo:.6f}, first overflow at {hi:.6f}")
print(f"log(float32 max) = {np.log(np.finfo(np.float32).max):.6f}")
