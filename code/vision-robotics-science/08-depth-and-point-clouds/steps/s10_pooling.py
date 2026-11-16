"""Three ways to pool over the points, each in its own trained PointNet: maximum, mean and
sum. Accuracy on all 128 points, and with half of them dropped at random."""
import numpy as np
from pointnets import accuracy, trained
from shapes import clouds

x, y = clouds(500, seed=2)
rng = np.random.default_rng(0)
half = np.stack([c[rng.permutation(len(c))[:len(c) // 2]] for c in x])
for pool in ("max", "mean", "sum"):
    model = trained(net="pointnet", pool=pool)
    print(f"{pool:>4} pooling: accuracy {accuracy(model, x, y):.3f} on 128 points,"
          f" {accuracy(model, half, y):.3f} on 64")
