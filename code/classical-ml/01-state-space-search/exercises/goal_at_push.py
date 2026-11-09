"""Exercise 4: uniform-cost search that stops when the goal is first generated, not when it is expanded."""
from heapq import heappop, heappush


def ucs(edges, start, goal, test_at_push):
    best = {start: 0}
    frontier = [(0, start)]
    while frontier:
        g, node = heappop(frontier)
        if g > best[node]:
            continue
        if node == goal:
            return g
        for nxt, c in edges[node].items():
            if nxt not in best or g + c < best[nxt]:
                best[nxt] = g + c
                if test_at_push and nxt == goal:
                    return g + c
                heappush(frontier, (g + c, nxt))
    return None


def maze_edges(rows):
    """Edges of a mud maze: the cost of a move depends only on the cell entered, as in the chapter."""
    edges = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != "#":
                edges[r, c] = {}
                for nxt in ((r - 1, c), (r, c + 1), (r + 1, c), (r, c - 1)):
                    if rows[nxt[0]][nxt[1]] != "#":
                        edges[r, c][nxt] = 5 if rows[nxt[0]][nxt[1]] == "~" else 1
    return edges


MAZE = [
    "#################################",
    "#                               #",
    "#            ~~~~~              #",
    "#     ##     ~~~~~     ##       #",
    "#     ##     ~~~~~     ##       #",
    "#S    ##     ~~~~~     ##      G#",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#            ~~~~~              #",
    "#################################",
]
TRIANGLE = {"S": {"G": 10, "A": 1}, "A": {"G": 2}, "G": {}}
if __name__ == "__main__":
    edges = maze_edges(MAZE)
    print("maze, test at expansion:", ucs(edges, (5, 1), (5, 31), False))
    print("maze, test at push:     ", ucs(edges, (5, 1), (5, 31), True))
    print("triangle, test at expansion:", ucs(TRIANGLE, "S", "G", False))
    print("triangle, test at push:     ", ucs(TRIANGLE, "S", "G", True))
