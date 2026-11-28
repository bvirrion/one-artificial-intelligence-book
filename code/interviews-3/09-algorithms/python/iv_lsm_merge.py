import heapq

TOMBSTONE = object()


def merge_runs(runs):
    """runs: sorted lists of (key, value), newest run first, each key at most
    once per run. Yield the live (key, value) pairs in key order: for each
    key the newest run wins, and a TOMBSTONE value deletes it. A heap of
    (key, run index) merges the runs lazily, one item per run in memory."""
    heap = []
    iters = [iter(r) for r in runs]
    for i, it in enumerate(iters):
        for key, value in it:
            heap.append((key, i, value))
            break
    heapq.heapify(heap)
    while heap:
        key, i, value = heap[0]  # the smallest key, from the newest run
        while heap and heap[0][0] == key:  # drop every older version of it
            _, j, _ = heapq.heappop(heap)
            nxt = next(iters[j], None)
            if nxt is not None:
                heapq.heappush(heap, (nxt[0], j, nxt[1]))
        if value is not TOMBSTONE:
            yield key, value
