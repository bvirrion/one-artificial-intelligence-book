"""Exercise 8: two disjoint pattern databases, counting only the moves of each pattern's own tiles."""
from collections import deque

import common  # noqa: F401
from s01_agent import astar
from s02_eight import Sliding, scramble
from s03_table import exact_distances


def key(state, pattern):
    return tuple(state.index(t) for t in pattern)


def build(n, pattern):
    """Zero-one search: a move costs 1 only if it moves a tile of the pattern. The blank is part of the state."""
    goal = tuple(t if t in pattern or t == 0 else -1 for t in tuple(range(1, n * n)) + (0,))
    best = {goal: 0}
    frontier = deque([goal])
    while frontier:
        state = frontier.popleft()
        blank = state.index(0)
        for step in (-n, n, -1, 1):
            other = blank + step
            if 0 <= other < n * n and not (abs(step) == 1 and other // n != blank // n):
                tiles = list(state)
                cost = 1 if tiles[other] in pattern else 0
                tiles[blank], tiles[other] = tiles[other], tiles[blank]
                child = tuple(tiles)
                if best[state] + cost < best.get(child, 1 << 30):
                    best[child] = best[state] + cost
                    (frontier.append if cost else frontier.appendleft)(child)
    table = {}
    for state, d in best.items():
        k = key(state, pattern)
        table[k] = min(d, table.get(k, 1 << 30))
    return table


def compare(count=100):
    p, q = (1, 2, 3, 4), (5, 6, 7, 8)
    tp, tq = build(3, p), build(3, q)
    distance = exact_distances()
    probe = Sliding(3, (1, 2, 3, 4, 5, 6, 7, 8, 0))
    over = sum(tp[key(s, p)] + tq[key(s, q)] > d for s, d in distance.items())
    dominated = sum(tp[key(s, p)] + tq[key(s, q)] >= probe.manhattan(s) for s in distance)
    plain = better = 0
    for seed in range(count):
        puzzle = scramble(3, 200, seed)
        plan, a = astar(puzzle, puzzle.manhattan)
        same, b = astar(puzzle, lambda s: tp[key(s, p)] + tq[key(s, q)])
        assert len(plan) == len(same)
        plain += a["expanded"]
        better += b["expanded"]
    return len(tp), len(tq), over, dominated, len(distance), plain / count, better / count


if __name__ == "__main__":
    print("entries, entries, overestimates, at least Manhattan, states, mean expanded Manhattan, additive:")
    print(compare())
