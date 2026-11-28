"""Exercise 8: a 4,096-cube matrix product in mma.m16n8k16 instructions, and its time at the
A100's published tensor-core peak: a lower bound, with no memory traffic counted."""
M = N = K = 4096
mmas = (M // 16) * (N // 8) * (K // 16)
fmas = M * N * K
cores, per_clock, clock = 432, 256, 1.41e9           # A100 whitepaper
seconds = fmas / (cores * per_clock * clock)
print(f"{mmas:,} mma instructions, {fmas:,} multiply-adds")
print(f"at the peak: {seconds * 1e3:.3f} ms, {2 * fmas / seconds / 1e12:.0f} TFLOP/s")
print(f"operands once each, 16-bit: {2 * (M * K + K * N + M * N) / 1e6:.0f} MB, "
      f"{2 * (M * K + K * N + M * N) / 1555e9 * 1e3:.3f} ms at 1,555 GB/s")
