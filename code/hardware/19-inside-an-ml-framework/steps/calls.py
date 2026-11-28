"""Timing calls too short for a clock: a loop of k calls timed as one, divided by k."""
from lab.timing import interleave, measure


def loops(n):
    """Calls per timed loop: enough that a loop takes far longer than reading the clock."""
    return max(1, min(1000, 10**6 // max(n, 1)))


def per_call(fn, k, repeat=15):
    def loop():
        for _ in range(k):
            fn()
    return measure(loop, repeat=repeat, warmup=3).median / k


def per_call_interleaved(loops, k, rounds=7):
    """{name: a function making k calls} -> {name: seconds per call}, loops run in turn."""
    runs = interleave(loops, rounds=rounds)
    return {name: t.median / k for name, t in runs.items()}
