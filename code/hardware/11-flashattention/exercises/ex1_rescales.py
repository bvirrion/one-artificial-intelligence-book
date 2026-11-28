"""How often does the online softmax rescale? In one pass over n values in random order, the
running max changes each time a new record appears: about ln n + 0.58 times on average. Counted
over 2,000 random vectors for n = 10 to 100,000, element by element and in chunks of 256."""
import numpy as np

g = np.random.default_rng(0)
for n in (10, 100, 1000, 10_000, 100_000):
    per_element, per_chunk = [], []
    for _ in range(2000 if n <= 10_000 else 200):
        x = g.standard_normal(n)
        running = np.maximum.accumulate(x)
        per_element.append(1 + np.count_nonzero(running[1:] > running[:-1]))
        chunk_max = running[np.minimum(np.arange(255, n + 255, 256), n - 1)]   # after each chunk
        per_chunk.append(1 + np.count_nonzero(chunk_max[1:] > chunk_max[:-1]))
    print(f"n {n:6d}: {np.mean(per_element):5.2f} changes element by element"
          f" (ln n + 0.58 = {np.log(n) + 0.5772:5.2f}), {np.mean(per_chunk):5.2f} in chunks of 256")
