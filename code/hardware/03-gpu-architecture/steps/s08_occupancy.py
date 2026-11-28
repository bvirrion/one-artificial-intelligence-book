"""Resident warps per SM for blocks of 256 threads, under the published compute capability 8.0
limits (the A100's): as a thread uses more registers, or a block more shared memory, fewer
fit."""
from lab.gpusim import CC80, occupancy

L = CC80
print(f"per SM: {L['max_warps_per_sm']} warps, {L['max_blocks_per_sm']} blocks, "
      f"{L['registers_per_sm']:,} registers, {L['shared_per_sm'] // 1024} KiB shared memory")
print("registers  shared KiB  blocks  warps  occupancy  limited by")
for regs, kib in [(32, 0), (64, 0), (96, 0), (128, 0), (255, 0), (32, 16), (32, 32), (32, 48),
                  (32, 96)]:
    o = occupancy(L, 256, regs, kib * 1024)
    print(f"{regs:9d} {kib:11d} {o['blocks_per_sm']:7d} {o['warps_per_sm']:6d} "
          f"{o['occupancy']:10.0%}  {o['limiter']}")
