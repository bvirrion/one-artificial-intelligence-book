"""Weekend problem: a warehouse robot, Manhattan distance, and the price of weighting it."""
import random
from heapq import heappop, heappush

HEIGHT, WIDTH = 25, 61


def make_warehouse(seed=7):
    """Racks are walls. Aisles every 4 columns, cross aisles every 6 rows; a third of the aisles cost 3."""
    rng = random.Random(seed)
    slow_col = {c: rng.random() < 1 / 3 for c in range(1, WIDTH - 1, 4)}
    slow_row = {r: rng.random() < 1 / 3 for r in range(1, HEIGHT - 1, 6)}
    cost = {}
    for r in range(1, HEIGHT - 1):
        for c in range(1, WIDTH - 1):
            cross, aisle = r in slow_row, c in slow_col
            if cross or aisle:
                cost[r, c] = 3 if (cross and slow_row[r]) or (aisle and slow_col[c]) else 1
    return cost


def neighbours(cell, cost):
    r, c = cell
    for nxt in ((r - 1, c), (r, c + 1), (r + 1, c), (r, c - 1)):
        if nxt in cost:
            yield nxt


def search(cost, start, goal, weight, prefer_deep=False):
    def h(cell):
        return weight * (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))

    best = {start: 0}
    frontier = [(h(start), 0, start)]
    expanded = 0
    while frontier:
        f, _, cell = heappop(frontier)
        g = best[cell]
        if f > g + h(cell):
            continue
        expanded += 1
        if cell == goal:
            return g, expanded, best
        for nxt in neighbours(cell, cost):
            new = g + cost[nxt]
            if nxt not in best or new < best[nxt]:
                best[nxt] = new
                heappush(frontier, (new + h(nxt), h(nxt) if prefer_deep else 0, nxt))
    return None


def orders(cost, n, seed):
    rng = random.Random(seed)
    cells = sorted(cost)
    return [tuple(rng.sample(cells, 2)) for _ in range(n)]


def table(cost, jobs, weights):
    optimal = [search(cost, s, t, 0)[0] for s, t in jobs]
    rows = []
    for w in weights:
        runs = [search(cost, s, t, w) for s, t in jobs]
        ratios = [r[0] / o for r, o in zip(runs, optimal, strict=True)]
        expanded = [r[1] for r in runs]
        rows.append((w, sum(expanded) / len(jobs), max(expanded), sum(ratios) / len(jobs), max(ratios)))
    return rows


def must_expand(cost, start, goal):
    """Cells with g*(n) + h(n) below the optimal cost, which any run of A* has to expand, and how many it did expand."""
    optimal, _, _ = search(cost, start, goal, 0)
    dist = {start: 0}
    frontier = [(0, start)]
    while frontier:
        d, cell = heappop(frontier)
        if d > dist[cell]:
            continue
        for nxt in neighbours(cell, cost):
            if nxt not in dist or d + cost[nxt] < dist[nxt]:
                dist[nxt] = d + cost[nxt]
                heappush(frontier, (d + cost[nxt], nxt))
    h = lambda cell: abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])  # noqa: E731
    below = sum(dist[c] + h(c) < optimal for c in cost)
    equal = sum(dist[c] + h(c) == optimal for c in cost)
    return optimal, h(start), below, equal, search(cost, start, goal, 1)[1]


WEIGHTS = (0, 1, 1.1, 1.25, 1.5, 2, 3, 5)
if __name__ == "__main__":
    cost = make_warehouse()
    print("cells", len(cost), " congested", sum(v == 3 for v in cost.values()))
    print("max neighbours", max(sum(1 for _ in neighbours(c, cost)) for c in cost))
    for seed in (1, 2):
        jobs = orders(cost, 200, seed)
        print(f"200 orders, seed {seed}")
        print("weight  mean expanded  worst expanded  mean ratio  worst ratio")
        for w, mean, worst, ratio, wr in table(cost, jobs, WEIGHTS):
            print(f"{w:6} {mean:14.1f} {worst:15d} {ratio:11.4f} {wr:12.3f}")
    s, t = orders(cost, 200, 1)[0]
    print("first order", s, t, " optimal, h(start), cells below, cells equal, expanded:", must_expand(cost, s, t))
    print("the same order, smaller h first among ties:", search(cost, s, t, 1, prefer_deep=True)[1])
    jobs = orders(cost, 200, 1)
    routes = [search(cost, a, b, 0)[0] for a, b in jobs]
    print("mean optimal cost", round(sum(routes) / 200, 1))
    print("mean Manhattan distance", round(sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in jobs) / 200, 1))
