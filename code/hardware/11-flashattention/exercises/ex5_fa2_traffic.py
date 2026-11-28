"""FlashAttention-2's loop order on s07's model: Q read once, O and L written once, K and V read
once for each of the T / br tiles of Q. Against Algorithm 1's count, T = 4,096, d = 64, M = 96
KiB, for Q tiles of 64, 128 and 256 rows."""
from math import ceil

import common  # noqa: F401
from s01_standard import standard_traffic
from s07_traffic_model import flash_traffic

T, d, M = 4096, 64, 96 * 1024 // 2
std, fa1 = sum(standard_traffic(T, d)), flash_traffic(T, d, M)
print(f"Algorithm 1: {2 * fa1 / 2**20:5.1f} MiB, {std / fa1:4.1f} times less than standard")
for br in (64, 128, 256):
    fa2 = 2 * T * d + T + 2 * T * d * ceil(T / br)
    print(f"FlashAttention-2, Q tiles of {br:3d}: {2 * fa2 / 2**20:5.1f} MiB,"
          f" {std / fa2:4.1f} times less; {ceil(T / br)} blocks can run at once")
