import random
from collections import deque
from heapq import heappop, heappush


def make_maze(seed, height=21, width=41, walls=0.2, mud=0.2):
    rng = random.Random(seed)
    start, goal = (1, 1), (height - 2, width - 2)
    while True:
        cost = {}
        for r in range(1, height - 1):
            for c in range(1, width - 1):
                if rng.random() >= walls or (r, c) in (start, goal):
                    cost[r, c] = 5 if rng.random() < mud else 1
        if blind(cost, start, goal, "bfs"):
            return cost, start, goal


def neighbours(cell, cost):
    r, c = cell
    for nxt in ((r - 1, c), (r, c + 1), (r + 1, c), (r, c - 1)):
        if nxt in cost:
            yield nxt


def blind(cost, start, goal, kind):
    """Returns (path cost, cells expanded), or None if the goal cannot be reached."""
    parent = {start: None}
    frontier = deque([start])
    expanded = 0
    while frontier:
        cell = frontier.popleft() if kind == "bfs" else frontier.pop()
        expanded += 1
        if cell == goal:
            total = 0
            while parent[cell] is not None:
                total += cost[cell]
                cell = parent[cell]
            return total, expanded
        for nxt in neighbours(cell, cost):
            if nxt not in parent:
                parent[nxt] = cell
                frontier.append(nxt)
    return None


def best_first(cost, start, goal, weight):
    """Uniform-cost search for weight 0, A* for weight 1. Returns (path cost, cells expanded)."""

    def h(cell):
        return weight * (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))

    best = {start: 0}
    frontier = [(h(start), start)]
    expanded = 0
    while frontier:
        f, cell = heappop(frontier)
        g = best[cell]
        if f > g + h(cell):
            continue
        expanded += 1
        if cell == goal:
            return g, expanded
        for nxt in neighbours(cell, cost):
            new = g + cost[nxt]
            if nxt not in best or new < best[nxt]:
                best[nxt] = new
                heappush(frontier, (new + h(nxt), nxt))
    return None


MAZES = [make_maze(seed) for seed in range(100)]
OPTIMAL = [best_first(*m, 0)[0] for m in MAZES]
print("weight  mean expanded  mean ratio  worst ratio  above the bound")
for w in (1, 1.25, 1.5, 2, 3, 5, 10):
    runs = [best_first(*m, w) for m in MAZES]
    ratios = [total / opt for (total, _), opt in zip(runs, OPTIMAL, strict=True)]
    above = sum(r > w for r in ratios)
    print(f"{w:6} {sum(n for _, n in runs) / 100:14.0f} {sum(ratios) / 100:11.3f} {max(ratios):12.3f} {above:16d}")
