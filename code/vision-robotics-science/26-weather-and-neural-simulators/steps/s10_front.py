"""The fronts. On 1,024 points, for the 20 starts of 200 whose state at t = 1 has the
steepest front: the steepest slope, true and predicted. Then the error within 0.2 of each
front and away from it, at each resolution."""
import burgers
import fno
import numpy as np
import torch

model = fno.trained()
for n in (64, 256, 1024):
    x, y = (torch.tensor(a, dtype=torch.float32) for a in burgers.pairs(range(5000, 5200), n))
    with torch.no_grad():
        p = model(x)
    dx = 2 * np.pi / n
    slope = ((torch.roll(y, -1, 1) - y) / dx).abs()
    centre = slope.argmax(1, keepdim=True) * dx
    gap = (torch.arange(n) * dx - centre + np.pi) % (2 * np.pi) - np.pi
    near, err = gap.abs() < 0.2, (p - y).abs()
    print(f"{n:4d} points: error near the front {err[near].mean():.3f}, "
          f"away {err[~near].mean():.3f}")
steep = slope.max(1).values
top = steep.argsort(descending=True)[:20]
said = ((torch.roll(p, -1, 1) - p) / dx).abs().max(1).values
print(f"the 20 steepest fronts at 1,024 points: slope {steep[top].median():.0f} true, "
      f"{said[top].median():.0f} predicted (medians)")
