"""Exercise 4: what IDA* repeats, against A*, on the 8-puzzle."""
import common  # noqa: F401
from s01_agent import astar
from s02_eight import scramble
from s08_ida import ida


def compare(count=50):
    tree = graph = iterations = 0
    for seed in range(count):
        puzzle = scramble(3, 200, seed)
        length, stats = ida(puzzle, puzzle.manhattan)
        plan, a = astar(puzzle, puzzle.manhattan)
        assert length == len(plan)
        tree += stats["expanded"]
        graph += a["expanded"]
        iterations += stats["iterations"]
    return tree / count, graph / count, iterations / count


if __name__ == "__main__":
    print("mean expansions IDA*, A*, mean iterations:", compare())
