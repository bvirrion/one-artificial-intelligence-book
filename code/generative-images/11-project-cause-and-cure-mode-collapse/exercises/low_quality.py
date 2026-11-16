"""Exercise 6: where the samples outside every circle lie, for the small generator without a
fix and with R1 (seed 0): distance to the nearest mode, in bands."""
import _path  # noqa: F401
import torch
from s01_acceptance import GRID
from s03_collapse import Z, train
from s05_fixes import r1_loss

probe = torch.randn(2500, Z, generator=torch.Generator().manual_seed(9))
for name, kw in (("no fix", {}), ("R1, 0.1", {"d_loss": r1_loss})):
    G = train(0, **kw)
    with torch.no_grad():
        x = G(probe).double()
    d = torch.cdist(x, GRID.means).min(dim=1).values
    bands = [(0, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 9)]
    shares = " ".join(f"{((d >= a) & (d < b)).double().mean():.3f}" for a, b in bands)
    print(f"{name:8s} share at distance 0-0.15, 0.15-0.3, 0.3-0.5, beyond: {shares}")
