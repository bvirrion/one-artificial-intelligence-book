from collections import deque


def cheapest_hops(n, links, src):
    """links: (a, b, w) with w in {0, 1}, both directions: 0 inside a rack, 1
    across. Fewest cross-rack hops from src to every host, by 0-1 BFS: a
    0-edge goes to the front of the deque, a 1-edge to the back. O(V + E)."""
    adj = [[] for _ in range(n)]
    for a, b, w in links:
        adj[a].append((b, w))
        adj[b].append((a, w))
    dist = [None] * n
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v, w in adj[u]:
            if dist[v] is None or dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                q.appendleft(v) if w == 0 else q.append(v)
    return dist
