"""What each normalisation layer stores: learned parameters and buffers."""
from torch import nn

for layer in (nn.BatchNorm1d(64), nn.LayerNorm(64), nn.GroupNorm(8, 64)):
    learned = sum(p.numel() for p in layer.parameters())
    buffers = {name: tuple(b.shape) for name, b in layer.named_buffers()}
    print(f"{type(layer).__name__:12s} learned {learned:4d}  buffers {buffers}")
