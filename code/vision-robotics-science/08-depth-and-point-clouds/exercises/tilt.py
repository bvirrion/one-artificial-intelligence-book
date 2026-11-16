"""Exercise 8: the shapes were only ever turned about the vertical axis. Tip the test clouds
over, 90 degrees about x, and score the max-pooling PointNet; then each shape's accuracy."""
import _load  # noqa: F401
import numpy as np
import torch
from pointnets import trained
from shapes import SHAPES, clouds

model = trained(net="pointnet", pool="max")
x, y = clouds(500, seed=2)
tipped = x @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32).T
for name, z in (("upright", x), ("tipped over", tipped)):
    with torch.no_grad():
        pred = model(torch.tensor(z)).argmax(1).numpy()
    per = ", ".join(f"{s} {np.mean(pred[y == c] == c):.2f}" for c, s in enumerate(SHAPES))
    print(f"{name}: accuracy {np.mean(pred == y):.3f} ({per})")
