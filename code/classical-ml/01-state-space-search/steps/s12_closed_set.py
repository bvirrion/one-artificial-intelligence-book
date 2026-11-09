from heapq import heappop, heappush

EDGES = {"S": {"A": 1, "B": 1}, "A": {"C": 1}, "B": {"C": 3}, "C": {"G": 5}, "G": {}}
H = {"S": 6, "A": 6, "B": 0, "C": 0, "G": 0}


def astar(edges, h, start, goal, reopen):
    best = {start: 0}
    parent = {start: None}
    frontier = [(h[start], start)]
    closed = set()
    order = []
    while frontier:
        f, node = heappop(frontier)
        g = best[node]
        if f > g + h[node]:
            continue
        order.append(node)
        closed.add(node)
        if node == goal:
            path = [node]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return g, path[::-1], order
        for nxt, c in edges[node].items():
            if nxt in closed and not reopen:
                continue
            if nxt not in best or g + c < best[nxt]:
                best[nxt] = g + c
                parent[nxt] = node
                heappush(frontier, (g + c + h[nxt], nxt))
    return None


for reopen in (False, True):
    cost, path, order = astar(EDGES, H, "S", "G", reopen)
    print(f"reopen={reopen!s:5}  cost {cost}  path {'-'.join(path)}  expanded {' '.join(order)}")
