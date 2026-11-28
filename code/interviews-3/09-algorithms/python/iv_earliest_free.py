import heapq


def finish_times(durations, workers):
    """Jobs start in the given order, each on the worker that becomes free
    first (ties to the lowest worker id). Return each job's finish time."""
    free = [(0, w) for w in range(workers)]  # (time free, worker id)
    out = []
    for d in durations:
        t, w = heapq.heappop(free)
        out.append(t + d)
        heapq.heappush(free, (t + d, w))
    return out
