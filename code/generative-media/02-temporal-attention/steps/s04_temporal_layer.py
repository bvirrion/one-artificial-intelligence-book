"""One temporal block: at zero it does nothing; without positions it cannot tell order."""
import torch
from lab.videogen import TemporalBlock

B, F, N, d = 2, 8, 16, 64
torch.manual_seed(0)
h = torch.randn(B * F, N, d)  # the spatial layout of s03
block = TemporalBlock(d, heads=4)
print(f"zero-initialised: max |out - in| = {(block(h, F) - h).abs().max():.1f}, "
      f"{sum(p.numel() for p in block.parameters()):,} parameters")

perm = torch.randperm(F)


def shuffle(x):
    return x.view(B, F, N, d)[:, perm].reshape(B * F, N, d)


for position in (False, True):
    block = TemporalBlock(d, heads=4, position=position, zero_init=False)
    diff = (block(shuffle(h), F) - shuffle(block(h, F))).abs().max()
    print(f"position={position!s:5}: shuffling the frames in shuffles the outputs the same "
          f"way? max difference {diff:.1e}")
