from collections import deque

from s02_eight import scramble
from s08_ida import ida

PATTERN = (1, 2, 3, 4)


def key(state, pattern):
    return tuple(state.index(tile) for tile in pattern) + (state.index(0),)


def build(n, pattern):
    """Breadth first from the goal, over the positions of the pattern's tiles and the blank; others are ignored."""
    goal = tuple(t if t in pattern or t == 0 else -1 for t in tuple(range(1, n * n)) + (0,))
    distance = {key(goal, pattern): 0}
    frontier = deque([(goal, 0)])
    while frontier:
        state, d = frontier.popleft()
        blank = state.index(0)
        for step in (-n, n, -1, 1):
            other = blank + step
            if 0 <= other < n * n and not (abs(step) == 1 and other // n != blank // n):
                tiles = list(state)
                tiles[blank], tiles[other] = tiles[other], tiles[blank]
                child = tuple(tiles)
                k = key(child, pattern)
                if k not in distance:
                    # Each move costs 1 whether or not it moves a tile of the pattern.
                    distance[k] = d + 1
                    frontier.append((child, d + 1))
    return distance


if __name__ == "__main__":
    table = build(4, PATTERN)
    print("pattern database:", len(table), "entries, largest value", max(table.values()))
    print("scramble  length  expanded Manhattan  expanded with the database")
    for moves in (120, 200):
        puzzle = scramble(4, moves, 1)
        length, a = ida(puzzle, puzzle.manhattan)
        same, b = ida(puzzle, lambda s, p=puzzle: max(p.manhattan(s), table[key(s, PATTERN)]))
        assert same == length
        print(f"{moves:8d} {length:7d} {a['expanded']:18d} {b['expanded']:27d}", flush=True)
