"""Exercise 5: linear conflict added to Manhattan distance."""
import common  # noqa: F401
from s01_agent import astar
from s02_eight import scramble
from s03_table import exact_distances


def conflicts(puzzle, state):
    """Pairs of tiles in their goal row (or column) and in the wrong order there. Each adds 2 moves."""
    n, total = puzzle.n, 0
    for line in range(n):
        row = [state[line * n + c] for c in range(n)]
        col = [state[r * n + line] for r in range(n)]
        for tiles, axis in ((row, 0), (col, 1)):
            home = [puzzle.where[t][1 - axis] for t in tiles if t and puzzle.where[t][axis] == line]
            total += sum(a > b for i, a in enumerate(home) for b in home[i + 1 :])
    return 2 * total


def fewest_removals(home):
    """Tiles to take out of a line so that the rest are in order: its length less the longest increasing run."""
    longest = [1] * len(home)
    for i, a in enumerate(home):
        for j in range(i):
            if home[j] < a:
                longest[i] = max(longest[i], longest[j] + 1)
    return len(home) - max(longest, default=0)


def conflicts_right(puzzle, state):
    n, total = puzzle.n, 0
    for line in range(n):
        row = [state[line * n + c] for c in range(n)]
        col = [state[r * n + line] for r in range(n)]
        for tiles, axis in ((row, 0), (col, 1)):
            home = [puzzle.where[t][1 - axis] for t in tiles if t and puzzle.where[t][axis] == line]
            total += fewest_removals(home)
    return 2 * total


def compare(count=100):
    distance = exact_distances()
    probe = scramble(3, 0, 0)
    rows = {}
    for name, extra in (("pairs", conflicts), ("removals", conflicts_right)):
        over = sum(probe.manhattan(s) + extra(probe, s) > d for s, d in distance.items())
        plain = better = wrong = 0
        for seed in range(count):
            puzzle = scramble(3, 200, seed)
            plain += astar(puzzle, puzzle.manhattan)[1]["expanded"]
            plan, b = astar(puzzle, lambda s, p=puzzle, e=extra: p.manhattan(s) + e(p, s))
            wrong += len(plan) != distance[puzzle.start]
            better += b["expanded"]
        rows[name] = (over, wrong, plain / count, better / count)
    return rows, len(distance)


if __name__ == "__main__":
    print("overestimates among all states, wrong of 100, mean expanded Manhattan, mean expanded with conflicts:")
    print(compare())
