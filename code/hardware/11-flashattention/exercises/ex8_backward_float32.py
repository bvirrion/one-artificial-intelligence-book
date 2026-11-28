"""s12's backward run in float32 against autograd in float64, for T = 64 to 1,024: the largest
relative error of dQ, dK and dV, and the same for autograd itself in float32."""
import common  # noqa: F401
import numpy as np
import torch
from s04_tiled import flash
from s12_backward import flash_backward

g = np.random.default_rng(0)
for T in (64, 256, 1024):
    q, k, v, do = (g.standard_normal((T, 64)) for _ in range(4))
    ref, ref32 = [], []
    for dtype, out in ((torch.float64, ref), (torch.float32, ref32)):
        tq, tk, tv = (torch.tensor(x, dtype=dtype, requires_grad=True) for x in (q, k, v))
        (torch.softmax(tq @ tk.T / 8, dim=1) @ tv).backward(torch.tensor(do, dtype=dtype))
        out += [x.grad.double().numpy() for x in (tq, tk, tv)]
    f = [x.astype(np.float32) for x in (q, k, v, do)]
    o, lse = flash(*f[:3], 64, 64)
    mine = flash_backward(f[0], f[1], f[2], o, lse, f[3], 64, 64)
    err = max(np.abs(a - b).max() / np.abs(b).max() for a, b in zip(mine, ref, strict=True))
    err32 = max(np.abs(a - b).max() / np.abs(b).max() for a, b in zip(ref32, ref, strict=True))
    print(f"T {T:5d}: flash backward in float32 {err:.1e}, autograd in float32 {err32:.1e}")
