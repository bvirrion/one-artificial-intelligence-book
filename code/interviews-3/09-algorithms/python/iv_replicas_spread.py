def max_min_gap(positions, k):
    """Place k replicas on distinct positions (rack coordinates) to make the
    smallest gap between two replicas as large as possible; return that gap.
    Binary search on the gap: a greedy left-to-right placement decides
    whether a gap is achievable. O(n log n + n log range)."""
    p = sorted(positions)

    def fits(gap):
        count, last = 1, p[0]
        for x in p[1:]:
            if x - last >= gap:
                count, last = count + 1, x
        return count >= k

    lo, hi = 0, p[-1] - p[0]  # fits(lo) is always true
    while lo < hi:
        mid = (lo + hi + 1) // 2  # round up, or lo = mid never moves
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo
