"""Exercise 8: an admissible, inconsistent heuristic that makes reopening A* expand exponentially many times."""
from heapq import heappop, heappush


def family(n):
    """Levels v0 ... vn. Between vi and v(i+1): a direct edge, and a detour through ui cheaper by 2^(n-i-1)."""
    edges, h = {}, {}
    direct_total = sum(1 + 2 ** (n - i - 1) for i in range(n))
    for i in range(n):
        edges[f"v{i}"] = {f"v{i + 1}": 1 + 2 ** (n - i - 1), f"u{i}": 0.5}
        edges[f"u{i}"] = {f"v{i + 1}": 0.5}
        h[f"v{i}"] = 0
        h[f"u{i}"] = (n - i) * (direct_total + 1)
    tail = (n + 1) * (direct_total + 1)
    edges[f"v{n}"] = {"goal": tail}
    edges["goal"] = {}
    h[f"v{n}"] = 0
    h["goal"] = 0
    return edges, h


def astar(edges, h, start, goal):
    best = {start: 0}
    frontier = [(h[start], start)]
    expansions = {}
    while frontier:
        f, node = heappop(frontier)
        g = best[node]
        if f > g + h[node]:
            continue
        expansions[node] = expansions.get(node, 0) + 1
        if node == goal:
            return g, expansions
        for nxt, c in edges[node].items():
            if nxt not in best or g + c < best[nxt]:
                best[nxt] = g + c
                heappush(frontier, (g + c + h[nxt], nxt))
    return None


if __name__ == "__main__":
    print(" n  nodes  optimal cost - tail  expansions of last level  all expansions")
    for n in (2, 4, 6, 8, 10, 12, 14):
        edges, h = family(n)
        cost, count = astar(edges, h, "v0", "goal")
        tail = edges[f"v{n}"]["goal"]
        print(f"{n:2d} {len(edges):6d} {cost - tail:20.1f} {count[f'v{n}']:25d} {sum(count.values()):15d}")
