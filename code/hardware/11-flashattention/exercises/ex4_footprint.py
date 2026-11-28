"""Algorithm 1's tiles must fit on chip: Q and O tiles (br x d each), K and V tiles (bc x d),
the S tile (br x bc), and l and m (br each). The paper's rule bc = ceil(M / 4d), br = min(bc, d)
checked for d = 64 and 128 and M from 24 to 192 KiB of 2-byte elements."""
import common  # noqa: F401
from s07_traffic_model import flash_tiles

for d in (64, 128):
    for kib in (24, 48, 96, 192):
        M = kib * 1024 // 2
        br, bc = flash_tiles(d, M)
        need = 2 * br * d + 2 * bc * d + br * bc + 2 * br
        print(f"d {d:3d}, M {kib:3d} KiB: tiles {br:3d} x {bc:3d}, {need:6d} elements of {M},"
              f" {need / M:5.1%} {'fits' if need <= M else 'DOES NOT FIT'}")
