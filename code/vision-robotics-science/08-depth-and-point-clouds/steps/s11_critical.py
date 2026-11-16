"""The critical points of a cloud: the points that set at least one of the 256 maxima.
Every other point can move, within limits, or be removed without changing the global
feature."""
import numpy as np
import torch
from pointnets import trained
from shapes import SHAPES, clouds

model = trained(net="pointnet", pool="max")
x, y = clouds(500, seed=2)
with torch.no_grad():
    h = model.features(torch.tensor(x))                      # (500, 128, 256)
critical = [np.unique(a.numpy()) for a in h.argmax(1)]
sizes = np.array([len(c) for c in critical])
print(f"critical points per cloud of 128: median {np.median(sizes):.0f},"
      f" from {sizes.min()} to {sizes.max()}")
for c in range(len(SHAPES)):
    print(f"{SHAPES[c]:>8}: median {np.median(sizes[y == c]):.0f}")
kept = torch.tensor(np.stack([x[0][critical[0]]]))
with torch.no_grad():
    same = (model(kept) - model(torch.tensor(x[:1]))).abs().max()
print(f"cloud 0 reduced to its {len(critical[0])} critical points:"
      f" logits change by {same:.1e}")
