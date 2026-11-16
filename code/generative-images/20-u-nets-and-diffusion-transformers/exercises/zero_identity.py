"""Exercise 5: an untrained DiT with adaLN-Zero and one with random modulation: how much each
block changes its tokens, and the size of the model's output."""
import _path  # noqa: F401
import torch
from lab.denoisers import DiT, patchify

g = torch.Generator().manual_seed(0)
x, t = torch.randn(8, 1, 28, 28, generator=g), torch.rand(8, generator=g)
for zero in (True, False):
    model = DiT(1, 28, patch=4, d=64, layers=4, ada_zero=zero)
    with torch.no_grad():
        h = model.patch_in(patchify(x, 4)) + model.pos
        c = model.embed(t)
        changes = []
        for block in model.blocks:
            new = block(h, c)
            changes.append(float((new - h).norm() / h.norm()))
            h = new
        out = model(x, t)
    print(f"ada_zero={zero!s:5}: relative change per block "
          + " ".join(f"{v:.3f}" for v in changes) + f"; output size {out.abs().max():.3f}")
