"""Huffman's code: merge the two least likely, again and again."""
import heapq
from itertools import count

import numpy as np
from s05_corpus import frequencies, load


def huffman(symbols, p):
    tick = count()
    heap = [(q, next(tick), {s: ""}) for s, q in zip(symbols, p, strict=True)]
    heapq.heapify(heap)
    while len(heap) > 1:
        q0, _, code0 = heapq.heappop(heap)
        q1, _, code1 = heapq.heappop(heap)
        merged = {s: "0" + c for s, c in code0.items()} | {s: "1" + c for s, c in code1.items()}
        heapq.heappush(heap, (q0 + q1, next(tick), merged))
    return heap[0][2]


if __name__ == "__main__":
    symbols, p = frequencies(load())
    code = huffman(symbols, p)
    order = np.argsort(p)[::-1]
    for i in list(order[:4]) + list(order[-2:]):
        print(f"{symbols[i]!r:>6}  p = {p[i]:.6f}   code {code[symbols[i]]}")
