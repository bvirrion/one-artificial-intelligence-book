"""The baseline: SMALL's training step, 5 blocks of 10 steps each after a warm-up, the median of
each block, and the median and spread of the blocks."""
from lab.timing import interleave
from project import Setup

base = Setup()
blocks = interleave({"baseline": base.step}, rounds=5, repeat=10, warmup=5)["baseline"]
print("block medians (ms): " + ", ".join(f"{t * 1e3:.1f}" for t in blocks.times))
print(f"baseline step: median {blocks.median * 1e3:.1f} ms, "
      f"blocks from {min(blocks.times) * 1e3:.1f} to {max(blocks.times) * 1e3:.1f} ms")
