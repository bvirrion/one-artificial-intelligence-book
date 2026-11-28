import heapq
from collections import Counter


def no_adjacent(tokens):
    """An arrangement of tokens with no two equal neighbours, or None. Always
    place the most frequent remaining token that differs from the last one:
    the token just used is held back for one turn. O(n log k)."""
    heap = [(-c, t) for t, c in Counter(tokens).items()]
    heapq.heapify(heap)
    out, held = [], None
    while heap:
        c, t = heapq.heappop(heap)
        out.append(t)
        if held:
            heapq.heappush(heap, held)
        held = (c + 1, t) if c + 1 < 0 else None
    return out if held is None else None
