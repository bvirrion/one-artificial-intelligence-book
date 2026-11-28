def best_split(costs):
    """Split integer layer costs between two devices, any layer anywhere, to
    minimise the larger load. Bitset of reachable subset sums: bit s of
    `reach` says some subset sums to s. O(n x total / word size)."""
    total, reach = sum(costs), 1
    for c in costs:
        reach |= reach << c
    best = next(s for s in range(total // 2, -1, -1) if reach >> s & 1)
    return total - best  # the larger of the two loads
