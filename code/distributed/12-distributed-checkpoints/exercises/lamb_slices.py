"""Exercise 8: a layer-wise rule (LAMB's trust ratio, ||w|| / ||u|| per tensor) computed on slices of the flat vector.
"""
import torch
import torch.nn.functional as F
from lab.model import TinyGPT

torch.manual_seed(1)
params = list(TinyGPT(512, d=32, block_size=32).parameters())
w = torch.cat([p.detach().reshape(-1) for p in params])
u = torch.randn(w.numel(), generator=torch.Generator().manual_seed(2))  # stands for Adam's step direction
bounds = torch.tensor([0] + [p.numel() for p in params]).cumsum(0)
tensor_of = torch.repeat_interleave(torch.arange(len(params)), torch.tensor([p.numel() for p in params]))


def per_tensor(w, u):
    """The rule as written: one ratio per weight tensor."""
    ratio = torch.empty(len(params))
    for i in range(len(params)):
        a, b = bounds[i], bounds[i + 1]
        ratio[i] = w[a:b].norm() / u[a:b].norm()
    return ratio[tensor_of] * u


def per_slice(w, u, world):
    """A sharded optimiser that takes the norms of its own slice: one ratio per slice of each tensor."""
    n = -(-w.numel() // world)
    out = []
    for wp, up, tp in zip(F.pad(w, (0, world * n - w.numel())).split(n), F.pad(u, (0, world * n - u.numel())).split(n),
                          F.pad(tensor_of, (0, world * n - w.numel()), value=-1).split(n), strict=True):
        for i in tp.unique():
            mask = tp == i
            up[mask] = up[mask] * wp[mask].norm() / up[mask].norm()
        out.append(up)
    return torch.cat(out)[: w.numel()]


def partial_sums(w, u, world):
    """The same slices, but each rank sends per-tensor sums of squares, added up as an all-reduce would."""
    n = -(-w.numel() // world)
    ww, uu = torch.zeros(len(params), dtype=torch.float64), torch.zeros(len(params), dtype=torch.float64)
    for r in range(world):
        sl = slice(r * n, min((r + 1) * n, w.numel()))
        ww.index_add_(0, tensor_of[sl], w[sl].double() ** 2)
        uu.index_add_(0, tensor_of[sl], u[sl].double() ** 2)
    return ((ww.sqrt() / uu.sqrt()).float())[tensor_of] * u


if __name__ == "__main__":
    reference = per_tensor(w, u)
    print(f"{len(params)} tensors, {w.numel():,} values")
    for world in (2, 3, 4):
        naive = (per_slice(w, u.clone(), world) - reference).abs().max() / reference.abs().max()
        exact = (partial_sums(w, u, world) - reference).abs().max() / reference.abs().max()
        print(f"world {world}: ratio per slice differs by {naive:.2%}; ratio from partial sums by {exact:.1e}")
