def min_padding(lengths, B):
    """Split n requests into the fewest batches, ceil(n / B), of at most B
    each, every batch padded to its longest member, with the fewest padded
    tokens. Some optimal split groups requests consecutive in sorted order,
    so a DP over the sorted lengths suffices: best[k][i] is the least padding
    for the i shortest in k batches. O(n B ceil(n / B))."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    s, n = [lengths[i] for i in order], len(lengths)
    m, INF = -(-n // B), float("inf")
    best = [[0] + [INF] * n] + [[INF] * (n + 1) for _ in range(m)]
    cut = [[0] * (n + 1) for _ in range(m + 1)]
    for k in range(1, m + 1):
        for i in range(1, n + 1):
            run = 0
            for j in range(i - 1, max(i - B, 0) - 1, -1):  # batch k is s[j:i]
                run += s[j]
                cost = best[k - 1][j] + s[i - 1] * (i - j) - run
                if cost < best[k][i]:
                    best[k][i], cut[k][i] = cost, j
    batches, i = [], n
    for k in range(m, 0, -1):
        batches.append(order[cut[k][i]:i])
        i = cut[k][i]
    return best[m][n], batches[::-1]
