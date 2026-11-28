"""s08's count for group sizes 1 to 16, waves of 32 and of 128 programs, on a 16 x 16 grid of
C tiles: panels of A and B a wave needs at once. Group 1 is row-major order itself."""
import common  # noqa: F401
from s08_grouped import grouped, row_major

for wave in (32, 128):
    tiles = [row_major(p, 16, 16) for p in range(wave)]
    print(f"wave {wave:3d}, row-major: {len({m for m, _ in tiles}) + len({n for _, n in tiles})}"
          " panels")
    for group in (1, 2, 4, 8, 16):
        tiles = [grouped(p, 16, 16, group) for p in range(wave)]
        panels = len({m for m, _ in tiles}) + len({n for _, n in tiles})
        print(f"wave {wave:3d}, group {group:2d}: {panels} panels")
