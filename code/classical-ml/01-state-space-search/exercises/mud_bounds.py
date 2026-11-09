"""For the prose: which cells of the mud maze A* must expand, whichever way ties fall."""
import contextlib
import importlib.util
import io
from heapq import heappop, heappush
from pathlib import Path

spec = importlib.util.spec_from_file_location("astar", Path(__file__).parents[1] / "steps" / "s08_astar.py")
m = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(m)


def cost_from_start():
    dist = {m.START: 0}
    frontier = [(0, m.START)]
    while frontier:
        d, cell = heappop(frontier)
        if d > dist[cell]:
            continue
        for nxt in m.neighbours(cell):
            if nxt not in dist or d + m.cost(nxt) < dist[nxt]:
                dist[nxt] = d + m.cost(nxt)
                heappush(frontier, (d + m.cost(nxt), nxt))
    return dist


def counts():
    dist = cost_from_start()
    optimal = dist[m.GOAL]
    below = {c for c in dist if dist[c] + m.heuristic(c) < optimal}
    equal = {c for c in dist if dist[c] + m.heuristic(c) == optimal}
    _, expanded = m.search()
    left_of_pool = sum(c[1] < 13 for c in below)
    return {"below": len(below), "equal": len(equal), "left of the pool": left_of_pool, "expanded": len(expanded),
            "expanded below": sum(c in below for c in expanded), "expanded equal": sum(c in equal for c in expanded)}


if __name__ == "__main__":
    print(counts())
