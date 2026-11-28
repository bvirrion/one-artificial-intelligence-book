def min_cabling(n, links):
    """links: (cost, a, b). The cheapest set of links joining all n racks
    (Kruskal): take links cheapest first, skipping any whose ends are already
    joined. Returns (total cost, chosen links), or None if no tree exists."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    total, chosen = 0, []
    for cost, a, b in sorted(links):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            total += cost
            chosen.append((cost, a, b))
    return (total, chosen) if len(chosen) == n - 1 else None
