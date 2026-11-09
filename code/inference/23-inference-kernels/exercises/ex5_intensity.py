"""Exercise 23.5: multiply-adds per byte of weights for a batch of B vectors, and the batch at which one core's
arithmetic, not its memory, should start to bind. The rates are read from steps 5 and 9's captured outputs, so the
answer moves with them."""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
N = 4096
avx2 = next(line for line in (OUT / "s05_intrinsics.txt").read_text().splitlines() if line.startswith("avx2"))
rate = 4096 / float(avx2.split()[2])  # multiply-adds a nanosecond, with both vectors in cache
pass1 = float((OUT / "s09_batch.txt").read_text().splitlines()[1].split()[2])  # ms, batch 1
bandwidth = N * N * 4 / (pass1 * 1e6)  # bytes a nanosecond, i.e. GB/s
print(f"one core: {rate:.1f} multiply-adds a ns in cache, {bandwidth:.1f} GB/s of weights at batch 1")
for bits, size in (("float32", 4), ("8-bit, if as fast", 1)):
    print(f"{bits:17}: {', '.join(f'B={b} {b / size:5.2f}' for b in (1, 2, 4, 8, 16))} multiply-adds a byte")
    print(f"{'':17}  arithmetic binds from B = {rate * size / bandwidth:.1f}")
