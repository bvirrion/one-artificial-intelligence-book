"""Exercise 7: breadth first from both ends, on 8-puzzle states at distance 24."""
import common  # noqa: F401
from s01_agent import breadth_first
from s02_eight import Sliding
from s03_table import exact_distances


def bidirectional(puzzle):
    """Grow the smaller frontier by one whole level at a time; a level is finished before the meeting is trusted."""
    a, b = {puzzle.start: 0}, {puzzle.goal: 0}
    front_a, front_b = [puzzle.start], [puzzle.goal]
    expanded, best = 0, None
    level_a = level_b = 0
    while front_a and front_b:
        if best is not None and level_a + level_b >= best:
            return best, expanded
        if len(front_a) > len(front_b):
            a, b, front_a, front_b, level_a, level_b = b, a, front_b, front_a, level_b, level_a
        next_front = []
        for state in front_a:
            expanded += 1
            for action in puzzle.actions(state):
                child = puzzle.result(state, action)
                if child not in a:
                    a[child] = level_a + 1
                    next_front.append(child)
                    if child in b and (best is None or a[child] + b[child] < best):
                        best = a[child] + b[child]
        front_a, level_a = next_front, level_a + 1
    return best, expanded


def compare(length=24, count=50):
    distance = exact_distances()
    at_length = sorted(s for s, d in distance.items() if d == length)
    states = at_length[:: len(at_length) // count]
    one = two = 0
    for state in states[:count]:
        puzzle = Sliding(3, state)
        plan, stats = breadth_first(puzzle)
        found, expanded = bidirectional(puzzle)
        assert found == len(plan) == length
        one += stats["expanded"]
        two += expanded
    return one / count, two / count


if __name__ == "__main__":
    print("mean expanded, breadth first and from both ends:", compare())
