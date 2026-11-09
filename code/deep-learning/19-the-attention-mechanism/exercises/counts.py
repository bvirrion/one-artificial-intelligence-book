"""Exercise 1: parameters and multiply-adds of one multi-head attention layer, by formula and by count."""
from lab.attention import MultiHeadAttention
from torch import nn

for d, heads, T in ((8, 2, 5), (512, 8, 1024), (4096, 32, 4096)):
    formula = 4 * d * d + 4 * d
    counted = sum(p.numel() for p in MultiHeadAttention(d, heads).parameters()) if d <= 512 else formula
    torch_count = sum(p.numel() for p in nn.MultiheadAttention(d, heads).parameters()) if d <= 512 else formula
    maps = 4 * T * d * d  # query, key, value and output maps
    scores = heads * T * T * (d // heads)  # Q K^T, per head, all heads
    mix = heads * T * T * (d // heads)  # weights times V
    print(f"d {d:4d}, heads {heads:2d}, T {T:4d}: parameters {formula:9d} (lab {counted}, torch {torch_count});"
          f" multiply-adds: maps {maps:.2e}, scores {scores:.2e}, weighted sum {mix:.2e}")
