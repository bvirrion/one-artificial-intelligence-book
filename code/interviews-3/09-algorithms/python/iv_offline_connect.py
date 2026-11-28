def within_latency(n, links, queries):
    """links: (latency, a, b), undirected. queries: (a, b, limit). For each
    query, can a reach b using only links of latency <= limit? Offline: sort
    the queries by limit and add links in latency order to a union-find, so
    each link is added once. O((E + Q) log(E + Q))."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = sorted(links)
    answer, i = [None] * len(queries), 0
    for q in sorted(range(len(queries)), key=lambda q: queries[q][2]):
        a, b, limit = queries[q]
        while i < len(links) and links[i][0] <= limit:
            _, x, y = links[i]
            parent[find(x)] = find(y)
            i += 1
        answer[q] = find(a) == find(b)
    return answer
