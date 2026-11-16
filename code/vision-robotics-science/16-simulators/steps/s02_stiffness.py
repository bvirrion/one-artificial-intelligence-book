"""Stiffer floors, the same 1 ms step. A spring k on a mass m oscillates at sqrt(k / m)
rad/s, and semi-implicit Euler is stable only while the step is below 2 sqrt(m / k)."""
import numpy as np
from s01_drop import drop

for k in (1e5, 1e6, 3e6, 4e6, 1e7, 1e8):
    heights = drop(k)
    print(f"k = {k:11,.0f} N/m: stable below {2e3 * np.sqrt(1 / k):5.2f} ms; "
          f"highest after the drop {heights[np.argmin(heights):].max():7.2f} m")
