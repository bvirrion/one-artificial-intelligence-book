def kth_smallest(M, k):
    """k-th smallest (1-based) of an n x n integer matrix whose rows and columns
    are sorted. Binary search on the value: count the entries <= v with a
    staircase walk from the top-right corner in O(n). O(n log range)."""
    n = len(M)

    def at_most(v):
        count, j = 0, n - 1
        for i in range(n):
            while j >= 0 and M[i][j] > v:
                j -= 1
            count += j + 1
        return count

    lo, hi = M[0][0], M[-1][-1]
    while lo < hi:
        mid = (lo + hi) // 2
        if at_most(mid) >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo  # the smallest v with k entries <= v: a value in the matrix
