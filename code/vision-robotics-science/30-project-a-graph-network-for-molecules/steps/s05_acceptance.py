"""The acceptance test on the real models: five seeds of the network on each split, each
paired with the baseline molecule by molecule; and the margin, the share of the baseline's
error the network removes."""
import numpy as np
import runs
from accept import acceptance

for split in ("random", "scaffold"):
    trees = runs.errors(runs.baseline(split), split)
    nets = [runs.errors(runs.network(split, seed=s), split) for s in range(5)]
    passed, rows = acceptance(trees, nets)
    maes = np.array([e.mean() for e in nets])
    print(f"{split}: trees {trees.mean():.3f}; network by seed "
          + " ".join(f"{m:.3f}" for m in maes))
    for s, (diff, low, high) in enumerate(rows):
        print(f"  seed {s}: trees minus network {diff:+.3f}, "
              f"interval {low:+.3f} to {high:+.3f}")
    margin = 1 - maes.mean() / trees.mean()
    print(f"  margin {margin:4.0%} (seeds {1 - maes.max() / trees.mean():4.0%} to "
          f"{1 - maes.min() / trees.mean():4.0%}); acceptance {'PASS' if passed else 'FAIL'}")
