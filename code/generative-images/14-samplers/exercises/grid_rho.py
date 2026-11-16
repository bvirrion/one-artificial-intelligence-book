"""Exercise 6: Euler with 20 calls on Karras grids of rho = 1 to 20, on the ring: the error
against a 999-call Heun reference from the same start, and the sliced Wasserstein."""
import _path  # noqa: F401
import torch
from s01_baseline import quality, trained
from s05_euler_heun import karras_grid, solve

model, x = trained(), torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
ref = solve(model, x, karras_grid(500), heun=True)
for rho in (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0):
    y = solve(model, x, karras_grid(20, rho))
    err = float((y - ref).norm(dim=1).mean())
    print(f"rho {rho:4.1f}: error {err:.4f}, {quality(y)}")
