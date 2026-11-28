def min_assignment(cost):
    """cost[i][j]: job i on machine j, n jobs and n machines, n <= 15 or so.
    The cheapest one-to-one assignment, by DP over subsets: best[mask] is the
    cheapest way to place jobs 0..popcount(mask)-1 on the machines in mask.
    O(2^n n) time, O(2^n) memory, against n! for every permutation."""
    n = len(cost)
    INF = float("inf")
    best = [INF] * (1 << n)
    best[0] = 0
    for mask in range(1 << n):
        if best[mask] == INF:
            continue
        i = bin(mask).count("1")  # the next job to place
        if i == n:
            continue
        for j in range(n):
            if not mask >> j & 1:
                nxt = mask | 1 << j
                best[nxt] = min(best[nxt], best[mask] + cost[i][j])
    return best[-1]
