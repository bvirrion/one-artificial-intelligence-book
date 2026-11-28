import heapq


def smallest_range(lists):
    """Smallest [lo, hi] holding at least one value from each sorted list. Keep
    one pointer per list in a min-heap and track the maximum; advance the list
    holding the minimum until one list runs out. O(N log k) for N values."""
    heap = [(lst[0], i, 0) for i, lst in enumerate(lists)]
    heapq.heapify(heap)
    hi = max(lst[0] for lst in lists)
    best = (heap[0][0], hi)
    while True:
        lo, i, j = heapq.heappop(heap)
        if hi - lo < best[1] - best[0]:
            best = (lo, hi)
        if j + 1 == len(lists[i]):
            return best  # list i has no larger value: no range can drop lo
        nxt = lists[i][j + 1]
        hi = max(hi, nxt)
        heapq.heappush(heap, (nxt, i, j + 1))
