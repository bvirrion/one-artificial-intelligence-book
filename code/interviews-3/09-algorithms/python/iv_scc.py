def cyclic_groups(n, edges):
    """Strongly connected components with more than one job, or with a self
    loop: the groups of jobs that wait on each other. Kosaraju, iterative:
    finish order on the graph, then search the reversed graph in reverse
    finish order. O(V + E)."""
    adj, radj = [[] for _ in range(n)], [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        radj[b].append(a)
    order, seen = [], [False] * n
    for s in range(n):
        stack = [(s, iter(adj[s]))] if not seen[s] else []
        seen[s] = True
        while stack:
            u, it = stack[-1]
            v = next(it, None)
            if v is None:
                order.append(u)  # u finishes after everything it reaches
                stack.pop()
            elif not seen[v]:
                seen[v] = True
                stack.append((v, iter(adj[v])))
    comp, groups = [None] * n, []
    for s in reversed(order):
        if comp[s] is None:
            comp[s], todo, group = len(groups), [s], []
            while todo:
                u = todo.pop()
                group.append(u)
                for v in radj[u]:
                    if comp[v] is None:
                        comp[v] = comp[s]
                        todo.append(v)
            groups.append(sorted(group))
    loops = {a for a, b in edges if a == b}
    return sorted(g for g in groups if len(g) > 1 or g[0] in loops)
