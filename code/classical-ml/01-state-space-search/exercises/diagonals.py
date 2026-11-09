"""Exercise 6: diagonal moves. Manhattan distance can then exceed the true cost."""
import contextlib
import importlib.util
import io
from heapq import heappop, heappush
from pathlib import Path

spec = importlib.util.spec_from_file_location("table", Path(__file__).parents[1] / "steps" / "s09_table.py")
table = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(table)

MOVES = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]


def manhattan(cell, goal):
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


def chebyshev(cell, goal):
    return max(abs(cell[0] - goal[0]), abs(cell[1] - goal[1]))


def zero(cell, goal):
    return 0


def astar(cost, start, goal, h):
    best = {start: 0}
    frontier = [(h(start, goal), start)]
    expanded = 0
    while frontier:
        f, cell = heappop(frontier)
        g = best[cell]
        if f > g + h(cell, goal):
            continue
        expanded += 1
        if cell == goal:
            return g, expanded
        for dr, dc in MOVES:
            nxt = cell[0] + dr, cell[1] + dc
            if nxt in cost:
                new = g + cost[nxt]
                if nxt not in best or new < best[nxt]:
                    best[nxt] = new
                    heappush(frontier, (new + h(nxt, goal), nxt))
    return None


def table_rows():
    optimal = [astar(*m, zero) for m in table.MAZES]
    rows = {}
    for h in (zero, chebyshev, manhattan):
        runs = [astar(*m, h) for m in table.MAZES]
        ratios = [r[0] / o[0] for r, o in zip(runs, optimal, strict=True)]
        rows[h.__name__] = (sum(n for _, n in runs) / 100, sum(r > 1 for r in ratios), max(ratios))
    return rows


if __name__ == "__main__":
    print("heuristic  mean expanded  mazes with a dearer path  worst ratio")
    for name, (expanded, wrong, worst) in table_rows().items():
        print(f"{name:10s} {expanded:13.1f} {wrong:25d} {worst:12.3f}")
