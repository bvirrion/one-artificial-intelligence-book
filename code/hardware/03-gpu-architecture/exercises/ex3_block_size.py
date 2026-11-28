"""Exercise 3: occupancy against the block size at 64 and 72 registers a thread, under the compute
capability 8.0 limits."""
from lab.gpusim import CC80, occupancy

for threads in (32, 64, 128, 256, 512, 1024):
    for regs in (64, 72):
        o = occupancy(CC80, threads, regs, 0)
        print(f"{threads:5d} threads, {regs} registers: {o['blocks_per_sm']:2d} blocks, "
              f"{o['warps_per_sm']:2d} warps, limited by {o['limiter']}")
print(f"a block of 1,024 threads at 72 registers needs {1024 * 72:,} registers; an SM has "
      f"{CC80['registers_per_sm']:,}")
