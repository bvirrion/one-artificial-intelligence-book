"""Blocks with dropout under torch.utils.checkpoint. The recomputation in the backward draws
dropout masks again: with preserve_rng_state=False they are new masks."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def blocks(seed=0):
    torch.manual_seed(seed)
    return nn.ModuleList(nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Dropout(0.1),
                                       nn.Linear(256, 64)) for _ in range(4))


def gradient(mode):
    model, x = blocks(), torch.randn(32, 64, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(2)                                     # the dropout masks' draws
    for block in model:
        if mode == "plain":
            x = x + block(x)
        else:
            x = x + checkpoint(block, x, use_reentrant=False,
                               preserve_rng_state=(mode == "preserve"))
    x.square().mean().backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


plain = gradient("plain")
for mode in ("preserve", "fresh"):
    diff = (gradient(mode) - plain).abs().max().item()
    print(f"preserve_rng_state={mode == 'preserve'}: largest gradient difference "
          f"{diff:.2e}, equal {torch.equal(gradient(mode), plain)}")
