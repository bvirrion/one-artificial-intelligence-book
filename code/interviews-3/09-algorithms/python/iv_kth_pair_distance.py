def kth_pair_distance(xs, k):
    """k-th smallest (1-based) |x_i - x_j| over pairs i < j of integers.
    Binary search on the distance d; count the pairs at most d apart with
    two pointers over the sorted values in O(n). O(n log n + n log range)."""
    x = sorted(xs)

    def pairs_within(d):
        count, lo = 0, 0
        for hi in range(len(x)):
            while x[hi] - x[lo] > d:
                lo += 1
            count += hi - lo  # every pair (lo..hi-1, hi) is within d
        return count

    lo, hi = 0, x[-1] - x[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if pairs_within(mid) >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo
