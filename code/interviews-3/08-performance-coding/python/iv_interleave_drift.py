import statistics
import time


def compare(fa, fb, rounds=11, repeat=5, timer=time.perf_counter):
    """Median over rounds of time(fb) / time(fa). Each round runs a, b, b, a
    (an ABBA block): a drift of the machine that is linear over the round,
    such as heat building up, adds the same to both sides and cancels."""
    def one(fn):
        t0 = timer()
        for _ in range(repeat):
            fn()
        return timer() - t0

    ratios = []
    for _ in range(rounds):
        a1, b1, b2, a2 = one(fa), one(fb), one(fb), one(fa)
        ratios.append((b1 + b2) / (a1 + a2))
    return statistics.median(ratios)
