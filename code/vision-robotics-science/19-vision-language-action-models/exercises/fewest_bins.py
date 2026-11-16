"""Exercise 7: 100 demonstrations replayed through 2 to 32 bins per axis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import vla  # noqa: E402
from pushworld import REACH, Scene, demonstrate  # noqa: E402

for bins in (2, 3, 4, 6, 8, 12, 16, 24, 32):
    done = []
    for k in range(100):
        pair = vla.SEEN[k % len(vla.SEEN)]
        scene = Scene(k, *pair)
        for token in vla.tokenise(demonstrate(k, *pair)[3], bins):
            scene.move(vla.detokenise(token, bins))
        done.append(scene.success())
    print(f"{bins:2d} bins: worst error {REACH / bins * 100:5.2f} cm/s, "
          f"replayed {np.mean(done):4.0%}")
