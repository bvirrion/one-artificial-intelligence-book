"""Exercise 2: how long the Job controller's back-off delays add up to before a Job that always fails is failed."""


def delays(limit, first=10, cap=600):
    """The documented delays before each replacement: 10 s, 20 s, 40 s ..., capped at ten minutes."""
    return [min(first * 2**i, cap) for i in range(limit)]


for limit in (6, 10, 20):
    d = delays(limit)
    print(f"backoffLimit {limit:>2}: {limit + 1} failures, waits {d[:7]}{' ...' if limit > 7 else ''}, "
          f"{sum(d):,} s in all ({sum(d) / 60:.1f} min)")
