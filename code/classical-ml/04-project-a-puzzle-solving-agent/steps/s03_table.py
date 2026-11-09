from collections import Counter, deque

from s01_agent import astar
from s02_eight import Sliding, scramble


def exact_distances():
    """Breadth first from the goal: the true distance to the goal of every reachable state."""
    puzzle = Sliding(3, (1, 2, 3, 4, 5, 6, 7, 8, 0))
    distance = {puzzle.goal: 0}
    frontier = deque([puzzle.goal])
    while frontier:
        state = frontier.popleft()
        for a in puzzle.actions(state):
            child = puzzle.result(state, a)
            if child not in distance:
                distance[child] = distance[state] + 1
                frontier.append(child)
    return distance


def check(distance, count=200):
    """The acceptance test: on seeded instances, compare with the table, not with another solver."""
    wrong, expanded = 0, 0
    for seed in range(count):
        puzzle = scramble(3, 200, seed)
        plan, stats = astar(puzzle, puzzle.manhattan)
        wrong += len(plan) != distance[puzzle.start]
        expanded += stats["expanded"]
    return wrong, expanded / count


if __name__ == "__main__":
    distance = exact_distances()
    lengths = Counter(distance.values())
    print("states:", len(distance), " longest distance:", max(lengths))
    print("hardest states:", lengths[max(lengths)], " commonest distance:", lengths.most_common(1)[0])
    print("200 instances, plans of the wrong length, mean expanded:", check(distance))
