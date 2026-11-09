import torch
from torch import nn


class FeedForward(nn.Module):
    """Two linear maps with a ReLU between them, applied to every position on its own."""

    def __init__(self, d, d_ff):
        super().__init__()
        self.inner = nn.Linear(d, d_ff)
        self.outer = nn.Linear(d_ff, d)

    def forward(self, x):
        return self.outer(torch.relu(self.inner(x)))


def count(module):
    return sum(p.numel() for p in module.parameters())


torch.manual_seed(0)
layer = FeedForward(32, 128)
x = torch.randn(2, 5, 32)  # 2 sequences of 5 positions
one_at_a_time = torch.stack([layer(x[:, t]) for t in range(5)], dim=1)
print(f"parameters: {count(layer)}")
print(f"all at once against one at a time: {(layer(x) - one_at_a_time).abs().max():.1e}")
changed = x.clone()
changed[:, 3] += 1.0
moved = (layer(changed) - layer(x)).abs().amax(dim=(0, 2))
print(f"position 3 changed; the outputs moved by {[round(m, 2) for m in moved.tolist()]}")
print(f"at d 512 and d_ff 2048: {count(FeedForward(512, 2048))} parameters", end="")
print(f", against {count(nn.MultiheadAttention(512, 8))} for 8 heads of attention")
