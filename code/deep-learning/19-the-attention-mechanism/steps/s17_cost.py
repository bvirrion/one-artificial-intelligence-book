import time

import torch
from lab.attention import scaled_dot_product

torch.manual_seed(0)
d = 64


def cost(T, heads):
    """Best of three timings of one attention over T tokens; the memory its weights take."""
    q, k, v = (torch.randn(1, heads, T, d // heads) for _ in range(3))
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        _, weights = scaled_dot_product(q, k, v)
        best = min(best, time.perf_counter() - start)
    return 1000 * best, weights.numel() * weights.element_size() / 2**20


with torch.no_grad():
    for T in (256, 512, 1024, 2048):
        (ms1, mib1), (ms8, mib8) = cost(T, 1), cost(T, 8)
        print(f"T {T:4d}: 1 head {ms1:6.1f} ms, weights {mib1:6.2f} MiB;"
              f"  8 heads {ms8:6.1f} ms, weights {mib8:6.2f} MiB")
