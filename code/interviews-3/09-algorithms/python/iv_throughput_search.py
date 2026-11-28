def min_rate(shards, hours):
    """Smallest whole number of items per hour that finishes every shard within
    `hours`, when each hour is spent on one shard only. Binary search on the
    rate: the hours needed only fall as the rate rises."""
    if hours < len(shards):
        raise ValueError("fewer hours than shards: no rate is enough")

    def needed(rate):
        return sum(-(-s // rate) for s in shards)  # the ceiling of s / rate

    lo, hi = 1, max(shards)
    while lo < hi:
        mid = (lo + hi) // 2
        if needed(mid) <= hours:
            hi = mid
        else:
            lo = mid + 1
    return lo
