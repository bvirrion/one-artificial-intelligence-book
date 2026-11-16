"""Exercise 6: the operator with 4, 8, 12 and 24 frequencies per layer (cached): relative
error at 1,024 points, and the 20 steepest fronts' predicted slopes (true median 161)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import burgers  # noqa: E402
import fno  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

x, y = (torch.tensor(a, dtype=torch.float32) for a in burgers.pairs(range(5000, 5200), 1024))
dx = 2 * np.pi / 1024
steep = ((torch.roll(y, -1, 1) - y) / dx).abs().max(1).values
top = steep.argsort(descending=True)[:20]
for modes in (4, 8, 12, 24):
    model = fno.trained(modes=modes)
    with torch.no_grad():
        p = model(x)
    rel = float(((p - y).norm(dim=1) / y.norm(dim=1)).mean())
    said = ((torch.roll(p, -1, 1) - p) / dx).abs().max(1).values
    print(f"{modes:2d} frequencies: relative error {rel:.3f}, steepest fronts "
          f"{said[top].median():.0f} (true {steep[top].median():.0f})")
