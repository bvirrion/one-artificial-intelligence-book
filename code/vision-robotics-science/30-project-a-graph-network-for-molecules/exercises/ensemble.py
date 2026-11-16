"""Exercise 6: averaging predictions. The five seeds of the network averaged, and the network
averaged with the trees, on both splits."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import qm9  # noqa: E402
import runs  # noqa: E402

gaps = runs.gaps()
for split in ("random", "scaffold"):
    test = qm9.split(split)[2]
    trees = np.array(runs.baseline(split)["pred"])[test]
    nets = np.array([np.array(runs.network(split, s)["pred"])[test] for s in range(5)])
    single = np.mean([np.abs(p - gaps[test]).mean() for p in nets])
    five = np.abs(nets.mean(0) - gaps[test]).mean()
    mixed = np.abs((nets.mean(0) + trees) / 2 - gaps[test]).mean()
    print(f"{split:8s}: one network {single:.3f}, five averaged {five:.3f}, "
          f"five with the trees {mixed:.3f}")
