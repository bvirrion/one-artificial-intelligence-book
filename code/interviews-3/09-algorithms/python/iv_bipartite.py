from collections import deque


def two_colour(n, conflicts):
    """Colour jobs 0..n-1 with 0 or 1 so that no conflicting pair shares a
    colour, or return None. Every component gets its own BFS."""
    adj = [[] for _ in range(n)]
    for a, b in conflicts:
        adj[a].append(b)
        adj[b].append(a)
    colour = [None] * n
    for s in range(n):
        if colour[s] is not None:
            continue
        colour[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if colour[v] is None:
                    colour[v] = 1 - colour[u]
                    q.append(v)
                elif colour[v] == colour[u]:
                    return None  # an odd cycle
    return colour
