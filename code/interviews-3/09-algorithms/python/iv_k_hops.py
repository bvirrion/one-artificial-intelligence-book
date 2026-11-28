def cheapest_within(n, links, src, dst, k):
    """links: (a, b, cost), one-way, costs >= 0. The cheapest route from src
    to dst using at most k links, or None. Bellman-Ford for k rounds, each
    reading only the previous round's costs. O(k E)."""
    INF = float("inf")
    cost = [INF] * n
    cost[src] = 0
    for _ in range(k):
        prev = cost[:]  # without this copy a round can chain several links
        for a, b, c in links:
            if prev[a] + c < cost[b]:
                cost[b] = prev[a] + c
    return None if cost[dst] == INF else cost[dst]
