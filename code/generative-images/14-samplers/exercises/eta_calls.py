"""Exercise 5: DDIM with eta = 0 and eta = 1 on the digits at 5 to 1000 calls."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddim_grid
from s01_baseline import S
from s03_ddim import ddim
from s07_digits import digit_models, digit_quality

model, clf = digit_models()
for calls in (5, 10, 20, 50, 100, 1000):
    line = []
    for eta in (0.0, 1.0):
        g = torch.Generator().manual_seed(1)
        x = ddim(model, torch.randn(700, 64, generator=g), ddim_grid(S.T, calls), g, eta)
        line.append(f"eta {eta:.0f}: {digit_quality(clf, x)}")
    print(f"{calls:4d} calls: " + "; ".join(line))
