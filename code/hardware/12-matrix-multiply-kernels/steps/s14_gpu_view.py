"""The same hierarchy on a GPU, counted for a 4096 x 4096 x 4096 product in 2-byte floats. A
tile of m x n outputs, fed a k-deep slice of A (m x k) and of B (k x n), does 2mnk FLOPs for
(m + n) k elements loaded: m n / (m + n) FLOPs per byte, whatever k. Each level of the
hierarchy (block, warp, one tensor-core instruction) has its own tile and reads from the memory
above it; the block and warp sizes are illustrative. Against the A100's published rates (the
shared-memory figure is the FlashAttention paper's estimate). Counted, never timed."""
LEVELS = [("thread-block tile, from global memory", 128, 128),
          ("warp tile, from shared memory", 64, 64),
          ("mma 16x8x16, from registers", 16, 8)]
for name, m, n in LEVELS:
    per_byte = m * n / (m + n)                       # 2mnk / ((m + n) k x 2 bytes)
    print(f"{name:38s}: tile {m:4d} x {n:4d}, {per_byte:7.1f} FLOP per byte")
once = 2 * 4096**3 / (3 * 4096**2 * 2)                # A, B and C each moved once
print(f"whole product, each matrix moved once: {once:.0f} FLOP per byte")
peak, hbm, smem = 312e12, 1555e9, 19e12
print(f"A100 ridges: HBM {peak / hbm:.1f}, shared memory (estimated 19 TB/s) {peak / smem:.1f}"
      " FLOP per byte")
micro = 2 * 6 * 16 / ((6 + 16) * 4)                     # 2 m n / ((m + n) x 4 bytes)
print(f"this chapter's micro-kernel, 6 x 16 in 4-byte floats: {micro:.2f} FLOP per byte from L1")
