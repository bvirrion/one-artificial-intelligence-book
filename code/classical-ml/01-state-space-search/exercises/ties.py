"""Exercise 5: among frontier entries of equal f, prefer the one with the smaller h (the larger g)."""
import contextlib
import importlib.util
import io
from heapq import heappop, heappush
from pathlib import Path

spec = importlib.util.spec_from_file_location("table", Path(__file__).parents[1] / "steps" / "s09_table.py")
table = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(table)


def astar(cost, start, goal, prefer_deep):
    def h(cell):
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    best = {start: 0}
    frontier = [(h(start), h(start) if prefer_deep else 0, start)]
    expanded = 0
    while frontier:
        f, _, cell = heappop(frontier)
        g = best[cell]
        if f > g + h(cell):
            continue
        expanded += 1
        if cell == goal:
            return g, expanded
        for nxt in table.neighbours(cell, cost):
            new = g + cost[nxt]
            if nxt not in best or new < best[nxt]:
                best[nxt] = new
                heappush(frontier, (new + h(nxt), h(nxt) if prefer_deep else 0, nxt))
    return None


def empty_room(height=21, width=41):
    cost = {(r, c): 1 for r in range(1, height - 1) for c in range(1, width - 1)}
    return cost, (1, 1), (height - 2, width - 2)


if __name__ == "__main__":
    for name, mazes in (("empty room", [empty_room()]), ("100 mazes", table.MAZES)):
        for deep in (False, True):
            runs = [astar(*m, deep) for m in mazes]
            print(f"{name:10s} prefer_deep={deep!s:5} mean expanded {sum(n for _, n in runs) / len(runs):7.1f}"
                  f"  mean cost {sum(c for c, _ in runs) / len(runs):6.1f}")
