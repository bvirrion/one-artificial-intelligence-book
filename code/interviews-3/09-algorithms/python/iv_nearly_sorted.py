import heapq
from itertools import islice


def sort_nearly(stream, k):
    """Sort a stream in which every item is at most k places from its sorted
    position, keeping k items in a heap: pushing the next item and popping the
    smallest looks at k + 1 candidates, and the next item in sorted order is
    always among them. O(n log k) time, O(k) memory."""
    it = iter(stream)
    heap = list(islice(it, k))
    heapq.heapify(heap)
    for x in it:
        yield heapq.heappushpop(heap, x)  # push first, then pop
    while heap:
        yield heapq.heappop(heap)
