"""Where a value lands on 51 atoms between -10 and 10, and how it splits."""
import numpy as np

atoms = np.linspace(-10, 10, 51)
for v in (4.5, -4.5, 0.0, 9.9, 12.0):
    b = (min(max(v, -10), 10) + 10) / 0.4
    lo, hi = int(np.floor(b)), int(np.ceil(b))
    share = hi - b if hi != lo else 1.0
    print(f"{v:5.1f}: atoms {atoms[lo]:5.1f} and {atoms[hi]:5.1f}, mass {share:.3f} and {1 - share:.3f}")
print(f"spacing {atoms[1] - atoms[0]:.2f}; atoms for a spacing of 0.1 over the same range: {int(20 / 0.1) + 1}")
