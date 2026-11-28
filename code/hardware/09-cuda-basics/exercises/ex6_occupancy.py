"""Occupancy at 256 threads a block for register counts around s18's, and for s10's 1 KiB of
shared memory against a block that asks for 40 KiB: the compute capability 8.0 limits
(lab.gpusim.occupancy)."""
from lab.gpusim import CC80, occupancy

for regs in (24, 32, 40, 48, 64, 70, 96, 128, 255):
    o = occupancy(CC80, 256, regs, 0)
    print(f"{regs:3d} registers: {o['warps_per_sm']:2d} warps per SM, {o['occupancy']:6.1%},"
          f" limited by {o['limiter']}")
for smem in (1024, 40 * 1024):
    o = occupancy(CC80, 256, 9, smem)
    print(f"{smem // 1024:2d} KiB shared, 9 registers: {o['blocks_per_sm']} blocks,"
          f" {o['occupancy']:6.1%}, limited by {o['limiter']}")
