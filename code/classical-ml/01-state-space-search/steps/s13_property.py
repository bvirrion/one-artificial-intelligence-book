import random
from heapq import heappop, heappush


def random_graph(rng, n=30, degree=3):
    edges = {v: {} for v in range(n)}
    for v in range(n):
        for w in rng.sample(range(n), degree):
            if w != v:
                edges[v][w] = rng.randint(1, 20)
    return edges


def astar(edges, h, start, goal, reopen=True):
    best = {start: 0}
    frontier = [(h[start], start)]
    closed = set()
    expansions = 0
    while frontier:
        f, node = heappop(frontier)
        g = best[node]
        if f > g + h[node]:
            continue
        expansions += 1
        closed.add(node)
        if node == goal:
            return g, expansions
        for nxt, c in edges[node].items():
            if nxt in closed and not reopen:
                continue
            if nxt not in best or g + c < best[nxt]:
                best[nxt] = g + c
                heappush(frontier, (g + c + h[nxt], nxt))
    return None, expansions


def cost_to_goal(edges, goal):
    """h*: the exact cost from each node to the goal, by uniform-cost search on the reversed edges."""
    back = {v: {} for v in edges}
    for v, out in edges.items():
        for w, c in out.items():
            back[w][v] = c
    dist = {goal: 0}
    frontier = [(0, goal)]
    while frontier:
        d, v = heappop(frontier)
        if d > dist[v]:
            continue
        for w, c in back[v].items():
            if w not in dist or d + c < dist[w]:
                dist[w] = d + c
                heappush(frontier, (d + c, w))
    return dist


def trial(seed, make_h, reopen=True):
    """One graph, the same for every heuristic. Returns (agrees with uniform-cost search, expansions, its count)."""
    rng = random.Random(seed)
    while True:
        edges = random_graph(rng)
        dist = cost_to_goal(edges, 1)
        if 0 in dist:
            break
    exact = {v: dist.get(v, 10_000) for v in edges}
    h = make_h(random.Random(seed + 1_000_000), exact)
    optimal, ucs = astar(edges, dict.fromkeys(edges, 0), 0, 1)
    found, used = astar(edges, h, 0, 1, reopen)
    return found == optimal, used, ucs


def random_share(rng, exact):
    return {v: rng.random() * x for v, x in exact.items()}


HEURISTICS = {
    "exact cost": (lambda rng, exact: exact, True),
    "half the exact cost": (lambda rng, exact: {v: x / 2 for v, x in exact.items()}, True),
    "random share of it": (random_share, True),
    "same, closed set": (random_share, False),
    "3 times the exact cost": (lambda rng, exact: {v: 3 * x for v, x in exact.items()}, True),
}
if __name__ == "__main__":
    print("heuristic                wrong of 1000  A* expansions  uniform-cost expansions")
    for name, (make_h, reopen) in HEURISTICS.items():
        runs = [trial(seed, make_h, reopen) for seed in range(1000)]
        wrong = sum(not ok for ok, _, _ in runs)
        used, ucs = sum(r[1] for r in runs) / 1000, sum(r[2] for r in runs) / 1000
        print(f"{name:24s} {wrong:13d} {used:14.1f} {ucs:24.1f}")
