"""Exercise 8: the planted templates of s09 with more pixel noise: classes, sure share and the
smallest within-class spread."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from s08_images import class_audit
from s09_hidden import spread, templates

clf, (tx, ty, vx, vy) = fashion_classifier(), load_fashion()
for noise in (0.05, 0.1, 0.2, 0.3, 0.5):
    x = templates(tx, ty, clf, 2000, torch.Generator().manual_seed(3), noise=noise)
    classes, share, _ = class_audit(x, clf)
    s = [v for v in spread(x, clf, vx[2000:4000], vy[2000:4000]) if v is not None]
    print(f"noise {noise:4.2f}: classes {classes:2d}, sure {share:.3f},"
          f" spread from {min(s):.2f} to {max(s):.2f}")
