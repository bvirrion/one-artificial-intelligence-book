"""Exercise 1: the parameters of a temporal block, counted by hand and by PyTorch."""
from lab.videogen import TemporalBlock

for d in (32, 64):
    block = TemporalBlock(d, heads=4)
    counted = sum(p.numel() for p in block.parameters())
    by_hand = 2 * d + 4 * (d * d + d)  # LayerNorm, then query, key, value and output maps
    print(f"d={d}: PyTorch {counted:,}, by hand {by_hand:,}")
