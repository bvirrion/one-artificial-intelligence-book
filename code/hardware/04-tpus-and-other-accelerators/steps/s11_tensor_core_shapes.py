"""A 64 x 64 output tile with K = 64, cut into the warp-level mma.m16n8k16 instruction of the
PTX ISA (16-bit inputs): the instructions a warp issues, and the clocks they take on one A100
tensor core at its published 256 FMAs a clock."""
M, N, K = 64, 64, 64
m, n, k = 16, 8, 16                       # mma.m16n8k16: a 16 x 16 tile of A, a 16 x 8 of B
FMA_PER_CLOCK = 256                       # one A100 tensor core, FP16 inputs (whitepaper)

mmas = (M // m) * (N // n) * (K // k)
fmas = m * n * k
print(f"one mma.m16n8k16: {fmas:,} multiply-adds, {fmas // FMA_PER_CLOCK} tensor-core clocks")
print(f"a {M} x {N} x {K} tile: {mmas} mma instructions, {mmas * fmas:,} multiply-adds")
print(f"on the 4 tensor cores of an SM: {mmas * fmas // (4 * FMA_PER_CLOCK)} clocks at least")
print(f"a 128 x 128 TPU matrix unit does {128 * 128:,} multiply-adds a beat: "
      f"{mmas * fmas // (128 * 128)} beats, plus filling and draining")
