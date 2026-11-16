"""Exercise 7: the global error of Euler and Heun on the rho = 7 grid against a 1999-call Heun
reference, from 21 to 401 calls, and the order between successive doublings."""
import math

import _path  # noqa: F401
import torch
from s01_baseline import trained
from s05_euler_heun import karras_grid, solve

model, x = trained(), torch.randn(1000, 2, generator=torch.Generator().manual_seed(1))
ref, prev = solve(model, x, karras_grid(1000), heun=True), None
for calls in (21, 51, 101, 201, 401):
    e = float((solve(model, x, karras_grid(calls)) - ref).norm(dim=1).mean())
    y = solve(model, x, karras_grid((calls + 1) // 2), heun=True)
    h = float((y - ref).norm(dim=1).mean())
    order = ""
    if prev is not None:
        r = math.log(calls / prev[2])
        order = f"; orders {math.log(prev[0] / e) / r:.2f}, {math.log(prev[1] / h) / r:.2f}"
    print(f"{calls:3d} calls: Euler {e:.5f}, Heun {h:.5f}{order}")
    prev = (e, h, calls)
