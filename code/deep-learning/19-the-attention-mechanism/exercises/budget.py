"""Weekend problem: the T^2 budget. Counts by formula, and one attention timed on this laptop for each shape."""
import time

import torch
from lab.attention import scaled_dot_product


def timed(T, d, heads):
    q, k, v = (torch.randn(1, heads, T, d // heads) for _ in range(3))
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        scaled_dot_product(q, k, v)
        best = min(best, time.perf_counter() - start)
    return 1000 * best


torch.manual_seed(0)
with torch.no_grad():
    for T, d, heads in ((1024, 64, 1), (1024, 64, 4), (1024, 64, 16), (2048, 64, 1), (1024, 256, 1),
                        (1024, 256, 16), (2048, 256, 16)):
        flops = 2 * T * T * d  # scores and weighted sum, multiply-adds
        weights = heads * T * T * 4 / 2**20  # float32 MiB, one copy
        print(f"T {T:4d}, d {d:3d}, heads {heads:2d}: multiply-adds {flops:.2e}, weights {weights:5.0f} MiB,"
              f" {timed(T, d, heads):6.1f} ms on this laptop")
