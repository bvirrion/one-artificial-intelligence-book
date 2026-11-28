import statistics
import time


def time_it(fn, repeat=20, warmup=3, timer=time.perf_counter):
    """Median seconds of fn() over `repeat` timed calls, after `warmup` untimed
    ones (first-call costs: allocation, caches, lazy initialisation). Also
    returns the first call's time, kept apart, and the spread (q10, q90)."""
    t0 = timer()
    fn()
    first = timer() - t0
    for _ in range(warmup - 1):
        fn()
    times = []
    for _ in range(repeat):
        t0 = timer()
        fn()
        times.append(timer() - t0)
    q = statistics.quantiles(times, n=10, method="inclusive")
    return {"median": statistics.median(times), "first": first,
            "q10": q[0], "q90": q[-1]}
