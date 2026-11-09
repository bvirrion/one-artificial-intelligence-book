"""Exercise 7: a graph on which weighted A* comes close to its bound."""
from heapq import heappop, heappush


def weighted_astar(edges, h, start, goal, w):
    best = {start: 0}
    frontier = [(w * h[start], start)]
    while frontier:
        f, node = heappop(frontier)
        g = best[node]
        if f > g + w * h[node]:
            continue
        if node == goal:
            return g
        for nxt, c in edges[node].items():
            if nxt not in best or g + c < best[nxt]:
                best[nxt] = g + c
                heappush(frontier, (g + c + w * h[nxt], nxt))
    return None


def graph(w, optimal):
    """S-A-G costs `optimal`. f(A) = 1 + w (optimal - 1), and the direct edge costs 0.5 less, so it is taken first."""
    edges = {"S": {"A": 1, "G": w * optimal - w + 0.5}, "A": {"G": optimal - 1}, "G": {}}
    h = {"S": optimal, "A": optimal - 1, "G": 0}
    return edges, h


if __name__ == "__main__":
    for w in (1.5, 2, 3):
        for optimal in (10, 100, 1000):
            edges, h = graph(w, optimal)
            found = weighted_astar(edges, h, "S", "G", w)
            print(f"w {w:3}  optimal {optimal:4d}  found {found:7.1f}  ratio {found / optimal:.4f}")
