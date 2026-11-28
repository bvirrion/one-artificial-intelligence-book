"""s01's formula: how much of standard attention's traffic is the T x T matrices, for head sizes
64 and 128 and T from 64 to 16,384. The T x T terms are 4 T^2 and the rest 4 T d."""
import common  # noqa: F401
from s01_standard import standard_traffic

for d in (64, 128):
    for T in (64, 128, 512, 2048, 16384):
        total = sum(standard_traffic(T, d))
        print(f"d {d:3d}, T {T:5d}: T x T matrices {4 * T * T / total:6.1%} of the traffic")
