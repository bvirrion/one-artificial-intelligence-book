from collections import Counter


def schedule_length(jobs, n):
    """Fewest time slots to run unit jobs (one per slot) when two jobs of the
    same type must be at least n + 1 slots apart. The most frequent type, with
    count f, needs (f - 1) blocks of n + 1 slots plus a last block holding
    every type tied at f; if there are more jobs than that, no slot is idle."""
    counts = Counter(jobs).values()
    f = max(counts, default=0)
    tied = sum(1 for c in counts if c == f)
    return max(len(jobs), (f - 1) * (n + 1) + tied)
