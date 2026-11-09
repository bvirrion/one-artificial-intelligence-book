"""Exercise 4: lstsq on Filip for a range of cut-offs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_fitters import digits  # noqa: E402
from s04_nist import load  # noqa: E402

certified, y, p = load("Filip")
x = np.vander(p[:, 0], 11, increasing=True)
s = np.linalg.svd(x, compute_uv=False)
print("singular values / largest:", " ".join(f"{v:.1e}" for v in s / s[0]))
for rcond in (1e-10, 1e-13, 1e-14, 1e-15, 5e-16, 1e-16, 1e-18, 1e-20, None):
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=rcond)
    residual = y - x @ b
    print(f"rcond {str(rcond):>6}: rank {rank:>2}, digits {digits(b, certified):5.2f}, "
          f"residual SD {np.sqrt(residual @ residual / 71):.6e}")
