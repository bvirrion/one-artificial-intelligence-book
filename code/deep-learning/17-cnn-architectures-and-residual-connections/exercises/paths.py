"""Weekend problem: paths through a stack of L residual blocks, and their lengths."""
import math

for blocks in (9, 54):
    counts = [math.comb(blocks, k) for k in range(blocks + 1)]
    total = sum(counts)
    mean, sd = blocks / 2, math.sqrt(blocks) / 2
    short = sum(counts[: blocks // 3 + 1]) / total
    print(f"L = {blocks:2d}: {total:,} paths; length mean {mean:.1f}, sd {sd:.2f};"
          f" share of length <= L/3: {short:.3f}")
counts = [math.comb(9, k) for k in range(10)]
print("L = 9, paths by length 0..9:", " ".join(str(c) for c in counts))
lo, hi = 10 // 2, 34 // 2  # Veit et al.: 110 layers = 54 blocks of 2 layers; paths of 10-34 layers
print(f"L = 54: share of paths with 5-17 blocks: {sum(math.comb(54, k) for k in range(lo, hi + 1)) / 2**54:.4f}")
