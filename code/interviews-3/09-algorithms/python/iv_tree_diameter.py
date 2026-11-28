from collections import deque


def farthest(adj, src):
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    far = max(dist, key=dist.get)
    return far, dist[far]


def diameter(adj):
    """Longest path, in edges, of a tree given as an adjacency dict: a BFS from
    any node ends at one end of a longest path, a second BFS finds the other."""
    a, _ = farthest(adj, next(iter(adj)))
    _, d = farthest(adj, a)
    return d
