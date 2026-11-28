"""s08's blocks with dropout at 0 and at 0.1: does preserve_rng_state=False change the
gradient when nothing random is recomputed? And where does the RNG state come in?"""
import common  # noqa: F401
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def gradient(p, mode):
    torch.manual_seed(0)
    model = nn.ModuleList(nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Dropout(p),
                                        nn.Linear(256, 64)) for _ in range(4))
    x = torch.randn(32, 64, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(2)
    for block in model:
        x = x + (block(x) if mode == "plain" else checkpoint(
            block, x, use_reentrant=False, preserve_rng_state=(mode == "preserve")))
    x.square().mean().backward()
    after = torch.rand(1).item()                 # the next draw after the step
    return torch.cat([q.grad.flatten() for q in model.parameters()]), after


for p in (0.0, 0.1):
    plain, after = gradient(p, "plain")
    for mode in ("preserve", "fresh"):
        g, a = gradient(p, mode)
        print(f"dropout {p}: preserve_rng_state={mode == 'preserve'}: gradient equal "
              f"{torch.equal(g, plain)}, next random number equal {a == after}")
