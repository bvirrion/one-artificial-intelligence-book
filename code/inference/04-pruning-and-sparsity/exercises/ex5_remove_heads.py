"""Exercise 5: block 1's four heads masked, and removed for real (the block's attention bypassed)."""
from pathlib import Path

import torch

source = (Path(__file__).resolve().parents[1] / "steps" / "s09_heads.py").read_text(encoding="utf8")
exec(source[: source.index("\n\nbase = full_loss")])  # model, val, loss_without, full_loss


class NoHeads(torch.nn.Module):
    """What an attention layer with no heads computes: its output projection, which has no bias, of nothing. The
    residual stream passes the block's attention unchanged."""

    def forward(self, x):
        return torch.zeros_like(x)


base = full_loss(model, val)  # noqa: F821
masked = loss_without([(1, h) for h in range(4)])  # noqa: F821
attention = model.blocks[1].attention  # noqa: F821
model.blocks[1].attention = NoHeads()  # noqa: F821
removed = full_loss(model, val)  # noqa: F821
model.blocks[1].attention = attention  # noqa: F821
print(f"block 1's heads masked: {masked - base:+.4f}; removed: {removed - base:+.4f}")
d = model.cfg.d  # noqa: F821
print(f"multiply-adds per token saved in block 1: {4 * d * d:,} for the four projections, plus the scores and the mix")
