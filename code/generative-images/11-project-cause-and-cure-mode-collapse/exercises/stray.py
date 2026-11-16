"""Exercise 2: the planted collapse of s02 with more stray samples: modes by the quarter rule
and by the one-sample rule."""
import _path  # noqa: F401
import torch
from s01_acceptance import audit
from s02_audit import collapsed, veegan_modes

for stray in (0.0, 0.01, 0.03, 0.1, 0.3):
    x = collapsed(2500, torch.Generator().manual_seed(0), stray=stray)
    modes, quality = audit(x)
    print(f"stray share {stray:4.2f}: quarter rule {modes:2d}, one-sample rule"
          f" {veegan_modes(x):2d}, quality {quality:.3f}")
