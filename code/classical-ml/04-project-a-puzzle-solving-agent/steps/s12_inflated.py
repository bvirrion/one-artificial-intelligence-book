from s01_agent import astar
from s02_eight import scramble
from s03_table import exact_distances


def weighted_check(distance, weight, count=200):
    wrong, expanded, excess = 0, 0, 0
    for seed in range(count):
        puzzle = scramble(3, 200, seed)
        plan, stats = astar(puzzle, lambda s, p=puzzle: weight * p.manhattan(s))
        assert plan is not None
        wrong += len(plan) != distance[puzzle.start]
        excess += len(plan) - distance[puzzle.start]
        expanded += stats["expanded"]
    return wrong, excess, expanded / count


if __name__ == "__main__":
    distance = exact_distances()
    print("weight  solved  not optimal  moves wasted  mean expanded")
    for weight in (1, 2, 3):
        wrong, excess, expanded = weighted_check(distance, weight)
        print(f"{weight:6d} {200:7d} {wrong:12d} {excess:13d} {expanded:14.1f}")
