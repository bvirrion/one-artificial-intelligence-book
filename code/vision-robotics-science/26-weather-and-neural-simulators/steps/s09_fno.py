"""A Fourier neural operator (cached), trained on 1,000 starts and their states at t = 1 on
64 points; tested on 200 new starts at 64 points and, without retraining, at 256 and 1,024.
At 1,024, also the 64-point answer interpolated: what running at the finer grid adds."""
import burgers
import fno
import numpy as np
import torch

model = fno.trained()
size = sum(p.numel() * (1 + p.is_complex()) for p in model.parameters())
print(f"operator: {size:,} real parameters, {model.report['seconds']:.0f} s on one core")


def relative(a, b):
    return float(((a - b).norm(dim=1) / b.norm(dim=1)).mean())


with torch.no_grad():
    for n in (64, 256, 1024):
        x, y = (torch.tensor(a, dtype=torch.float32)
                for a in burgers.pairs(range(5000, 5200), n))
        print(f"{n:4d} points: relative error {relative(model(x), y):.3f}")
    coarse = model(x[:, ::16]).numpy()
    grid = np.arange(1024) / 16
    fine = np.stack([np.interp(grid, np.arange(65), np.append(c, c[0])) for c in coarse])
    error = relative(torch.tensor(fine, dtype=torch.float32), y)
    print(f"1024 points, the 64-point answer interpolated: {error:.3f}")
