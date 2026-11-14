"""Exercise 2: this year's change against last year's, when the two renewal seasons are the
same size and when they are not; 200 draws of the desk each."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import LAUNCH, desk  # noqa: E402

for seasons in ((0.40, 0.40), (0.55, 0.40), (0.40, 0.55)):
    found = []
    for seed in range(200):
        w = desk(seasons=seasons, seed=seed)[0].sum(0)
        this, last = (w[s:s + 8].sum() / w[s - 8:s].sum() for s in (LAUNCH, LAUNCH - 52))
        found.append(this / last - 1)
    print(f"seasons {seasons}: this year against last {np.mean(found):+.3f} "
          f"(sd {np.std(found):.3f} over 200 draws)")
print("the effect on the whole desk, 0.9 of it treated: -0.072")
