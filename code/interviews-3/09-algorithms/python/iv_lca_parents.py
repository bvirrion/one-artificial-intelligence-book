def lca(parent, a, b):
    """Lowest common ancestor of a and b in a tree given by parent pointers
    (parent[root] is None), in O(depth) time and O(1) extra memory."""
    def depth(x):
        d = 0
        while parent[x] is not None:
            x, d = parent[x], d + 1
        return d

    da, db = depth(a), depth(b)
    for _ in range(da - db):
        a = parent[a]
    for _ in range(db - da):
        b = parent[b]
    while a != b:  # now at the same depth: climb together
        a, b = parent[a], parent[b]
    return a
