"""Exercise: Shannon's grouping rule, and Huffman's mean length as a sum over merges."""
import heapq
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_corpus import bits, frequencies, load  # noqa: E402
from s06_huffman import huffman  # noqa: E402

print(f"H(1/2, 1/3, 1/6) = {bits(np.array([1 / 2, 1 / 3, 1 / 6])):.6f}")
print(f"H(1/2, 1/2) + H(2/3, 1/3) / 2 = {bits(np.array([0.5, 0.5])) + bits(np.array([2 / 3, 1 / 3])) / 2:.6f}")

symbols, p = frequencies(load())
code = huffman(symbols, p)
heap = list(p)
heapq.heapify(heap)
weights, entropy_sum = 0.0, 0.0
worst = (0.0, 0.0, 0.0)
while len(heap) > 1:
    a, b = heapq.heappop(heap), heapq.heappop(heap)
    w = a + b
    split = bits(np.array([a / w, b / w]))
    weights += w
    entropy_sum += w * split
    worst = max(worst, (w * (1 - split), w, split))
    heapq.heappush(heap, w)
mean = sum(q * len(code[s]) for s, q in zip(symbols, p, strict=True))
print(f"sum of merged weights {weights:.4f}   Huffman mean length {mean:.4f}")
print(f"sum of weight x H(split) {entropy_sum:.4f}   H {bits(p):.4f}")
print(f"costliest merge: {worst[0]:.4f} bits lost, weight {worst[1]:.4f}, split entropy {worst[2]:.4f}")
