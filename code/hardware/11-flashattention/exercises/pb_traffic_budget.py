"""Weekend problem: the traffic budget. For on-chip memory M and head size d, which tile sizes
minimise the global traffic of one head's forward pass at T = 4,096? Tiles are powers of two
from 16 to 1,024 that fit on chip with every tile, l and m in 2-byte elements:
2 br d + 2 bc d + br bc + 2 br <= M. Algorithm 1's count (s07) depends only on bc; FlashAttention-2's
(ex5) only on br. The best of each, the paper's rule, and the counted traffic over T^2 d^2 / M."""
from math import ceil

import common  # noqa: F401
from s01_standard import standard_traffic
from s07_traffic_model import flash_tiles

T = 4096
SIZES = [2 ** e for e in range(4, 11)]


def fits(br, bc, d, M):
    return 2 * br * d + 2 * bc * d + br * bc + 2 * br <= M


def fa1(br, bc, d):
    return 2 * T * d + ceil(T / bc) * (3 * T * d + 4 * T)


def fa2(br, bc, d):
    return 2 * T * d + T + 2 * T * d * ceil(T / br)


def fits_f32(br, bc, d, M):            # O, the scores and l, m in float32: two elements each
    return 2 * br * d + 2 * bc * d + 2 * br * bc + 4 * br + br * d <= M


def best(count, d, M, fit=fits):
    options = [(count(br, bc, d), br, bc) for br in SIZES for bc in SIZES if fit(br, bc, d, M)]
    return min(options) if options else None


def main():
    for d in (64, 128):
        std = sum(standard_traffic(T, d))
        for kib in (48, 96, 192):
            M = kib * 1024 // 2
            br, bc = flash_tiles(d, M)
            rule = fa1(br, bc, d)
            line = (f"d {d:3d}, M {kib:3d} KiB: rule {br}x{bc} ratio {std / rule:4.1f}"
                    f" ({'fits' if fits(br, bc, d, M) else 'does not fit'}),"
                    f" count / (T^2 d^2 / M) = {rule / (T * T * d * d / M):4.2f}")
            for name, count in (("Alg. 1", fa1), ("FA-2", fa2)):
                b = best(count, d, M)
                line += (f"; {name} best {b[1]}x{b[2]} ratio {std / b[0]:4.1f}" if b
                         else f"; {name}: nothing fits")
            print(line)
            b1, b2 = best(fa1, d, M, fits_f32), best(fa2, d, M, fits_f32)
            print(f"    float32 O and scores: Alg. 1 best {b1[1]}x{b1[2]} ratio {std / b1[0]:4.1f};"
                  f" FA-2 best {b2[1]}x{b2[2]} ratio {std / b2[0]:4.1f}")
    std = sum(standard_traffic(T, 64))
    print(f"FA-2 with every re-read of K and V served by a cache, d 64: ratio"
          f" {std / (4 * T * 64 + T):4.1f}")


if __name__ == "__main__":
    main()
