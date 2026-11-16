"""A model that copies a share of its samples from the training set and draws the rest as
model B does: FID, and what the copy check finds."""
import _path  # noqa: F401
import torch
from lab.genmetrics import nearest_distance
from s01_two_models import TRAIN, fid, model_b

train = TRAIN[:20_000]
for share in (0.0, 0.1, 0.3, 0.5, 1.0):
    n_copy = int(share * 5000)
    x = torch.cat([TRAIN[:n_copy], model_b(5000 - n_copy)])
    order = torch.randperm(5000, generator=torch.Generator().manual_seed(0))
    x, copied = x[order], int((order[:500] < n_copy).sum())  # copies among the 500 checked
    nearest = nearest_distance(x[:500].flatten(1), train.flatten(1))[0]
    flagged = int((nearest < 0.5).sum())
    print(f"copies {share:4.0%}: FID {fid(x):5.1f}; of 500 checked, {copied:3} copies,"
          f" {flagged:3} flagged")
