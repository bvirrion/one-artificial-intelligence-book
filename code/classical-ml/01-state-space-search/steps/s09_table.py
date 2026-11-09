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
METHODS = {
    "breadth first": lambda m: blind(*m, "bfs"),
    "depth first": lambda m: blind(*m, "dfs"),
    "uniform cost": lambda m: best_first(*m, 0),
    "A*": lambda m: best_first(*m, 1),
}
OPTIMAL = [best_first(*m, 0)[0] for m in MAZES]
print("method          mean expanded  mean cost ratio  worst ratio")
for name, method in METHODS.items():
    runs = [method(m) for m in MAZES]
    ratios = [total / opt for (total, _), opt in zip(runs, OPTIMAL, strict=True)]
    mean_expanded = sum(n for _, n in runs) / len(runs)
    print(f"{name:15s} {mean_expanded:13.0f}  {sum(ratios) / 100:15.3f}  {max(ratios):11.3f}")
print("free cells per maze:", round(sum(len(m[0]) for m in MAZES) / 100))
