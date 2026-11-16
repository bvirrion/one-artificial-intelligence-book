"""Exercise 8: where the gradient goes. On scene 6's class map, with every logit at zero (all classes
equally likely), the share of the gradient's size that falls on each class's pixels, for the mean
cross-entropy and for the Dice loss of segnets.py."""
import _load  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from lab.detscenes import make_scenes
from segnets import CLASSES, class_map, dice_loss

truth = torch.tensor(np.stack([class_map(s) for s in make_scenes(32, seed=0)]))
share = np.bincount(truth.ravel().numpy(), minlength=CLASSES) / truth.numel()
print("share of pixels:", np.round(share, 3).tolist())
for name, f in [("cross-entropy", F.cross_entropy), ("Dice", dice_loss)]:
    logits = torch.zeros(len(truth), CLASSES, 64, 64, requires_grad=True)
    f(logits, truth).backward()
    size = logits.grad.abs().sum(1)                            # per pixel
    per_class = np.array([size[truth == c].sum().item() for c in range(CLASSES)])
    print(f"{name:>13}: share of the gradient by true class {np.round(per_class / per_class.sum(), 3).tolist()}")
