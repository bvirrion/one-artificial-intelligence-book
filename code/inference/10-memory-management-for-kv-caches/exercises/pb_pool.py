"""Weekend problem 10: the KV memory that keeps 64 generated chat requests in flight, fixed and paged, and the block
size that minimises it when every block carries a cost of its own."""
import numpy as np
from lab.trace import lengths

PER_TOKEN, T, N = 4096, 2048, 64
pairs = np.array(lengths(100_000, "chat", seed=7, block=T))
p, o = pairs[:, 0], pairs[:, 1]
final = p + o
print(f"1. fixed: {N} slots x {T * PER_TOKEN / 2**20:.0f} MiB = {N * T * PER_TOKEN / 2**20:.0f} MiB; "
      f"tokens at the end fill {final.mean() / T:.1%} of it")
print(f"2. a limit of 1024 positions cuts {np.mean(final > 1024):.1%} of the requests and saves "
      f"{N * 1024 * PER_TOKEN / 2**20:.0f} MiB")
held = (o * (p + (o - 1) / 2)).sum() / o.sum()  # tokens held at a moment chosen at random in the decoding
print(f"3. a request in flight holds {held:.0f} tokens on average: {N} of them {N * held * PER_TOKEN / 2**20:.0f} MiB")
rng = np.random.default_rng(1)
pick = rng.choice(len(o), size=(10_000, N), p=o / o.sum())  # in flight in proportion to how long they decode
now = p[pick] + rng.integers(0, o[pick])
blocks = (-(-now // 16)).sum(axis=1)
print(f"4. 99th percentile of the {N} requests' blocks of 16: {np.percentile(blocks, 99):.0f}, "
      f"{np.percentile(blocks, 99) * 16 * PER_TOKEN / 2**20:.0f} MiB (mean {blocks.mean():.0f})")
for c in (4, 4096, 65536):
    b = np.arange(1, 513)
    cost = (b[:, None] * -(-now[:200].ravel()[None, :] // b[:, None]) * PER_TOKEN + c * -(-now[:200].ravel()[None, :]
            // b[:, None])).mean(axis=1)
    print(f"5. c = {c:6,} bytes: best block {b[cost.argmin()]}, formula sqrt(2 c L / bytes per token) = "
          f"{np.sqrt(2 * c * now.mean() / PER_TOKEN):.1f}")
print(f"6. a block of 16 is best when c is about {16**2 * PER_TOKEN / (2 * now.mean()):,.0f} bytes")
