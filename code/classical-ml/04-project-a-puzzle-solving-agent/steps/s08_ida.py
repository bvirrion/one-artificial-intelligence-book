from s02_eight import scramble


def ida(puzzle, h):
    """Depth-first search with a limit on g + h, raised to the smallest value that exceeded it."""
    start = puzzle.initial()
    bound, stats = h(start), {"expanded": 0, "iterations": 0, "deepest": 0}
    path = [start]

    def go(state, g, last):
        total = g + h(state)
        if total > bound:
            return total
        if puzzle.is_goal(state):
            return True
        stats["expanded"] += 1
        stats["deepest"] = max(stats["deepest"], len(path))
        least = 1 << 60
        back = {"U": "D", "D": "U", "L": "R", "R": "L", None: None}[last]
        for a in puzzle.actions(state):
            if a != back:
                child = puzzle.result(state, a)
                path.append(child)
                t = go(child, g + 1, a)
                if t is True:
                    return True
                path.pop()
                least = min(least, t)
        return least

    while True:
        stats["iterations"] += 1
        t = go(start, 0, None)
        if t is True:
            return len(path) - 1, stats
        bound = t


if __name__ == "__main__":
    print("scramble  length  expanded  iterations  longest path held")
    for moves in (40, 80, 120, 160, 200):
        puzzle = scramble(4, moves, 1)
        length, stats = ida(puzzle, puzzle.manhattan)
        print(f"{moves:8d} {length:7d} {stats['expanded']:9d} {stats['iterations']:11d} {stats['deepest']:18d}")
