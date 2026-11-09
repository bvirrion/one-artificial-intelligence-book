"""A step size meant for float64, in float32, over 1 000 points."""
import numpy as np

rng = np.random.default_rng(0)
xs = rng.uniform(0.5, 3.0, size=1000).astype(np.float32)
exact = np.cos(xs.astype(np.float64))
print("float32 machine epsilon:", np.finfo(np.float32).eps)
print("cube root of it:", round(float(np.finfo(np.float32).eps) ** (1 / 3), 5))
print(f"{'h':>7}{'median error':>14}{'worst error':>13}{'nudge at x = 3':>16}")
for h in (1e-6, 1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 1e-1):
    h32 = np.float32(h)
    slope = (np.sin(xs + h32) - np.sin(xs - h32)) / (2 * h32)
    error = np.abs(slope.astype(np.float64) - exact)
    nudge = float(np.float32(3.0) + h32) - 3.0
    print(f"{h:7.0e}{np.median(error):14.1e}{error.max():13.1e}{nudge:16.3e}")
