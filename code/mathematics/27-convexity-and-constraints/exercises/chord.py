import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s02_chord import chord_violation  # noqa: E402

cases = (("e^x", lambda v: np.exp(v[:, 0]), -3, 3), ("ln x", lambda v: np.log(v[:, 0]), 0.01, 5),
         ("-ln x", lambda v: -np.log(v[:, 0]), 0.01, 5), ("x^3", lambda v: v[:, 0] ** 3, -2, 2),
         ("max(x, x^2)", lambda v: np.maximum(v[:, 0], v[:, 0] ** 2), -2, 2),
         ("sqrt|x|", lambda v: np.sqrt(np.abs(v[:, 0])), -4, 4))
for name, f, low, high in cases:
    gap, a, b, t = chord_violation(f, low, high)
    verdict = f"chord below the curve: a = {a[0]:.3f}, b = {b[0]:.3f}, t = {t:.2f}, gap {gap:.3f}" if gap > 1e-12 \
        else f"no violation found (largest gap {gap:.1e})"
    print(f"{name:>12}: {verdict}")
