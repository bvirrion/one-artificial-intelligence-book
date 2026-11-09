from s01_agent import breadth_first
from s02_eight import Sliding


def solvable(puzzle):
    """Johnson and Story's parity, for the 8-puzzle: an even number of inversions among the tiles."""
    tiles = [t for t in puzzle.start if t]
    inversions = sum(a > b for i, a in enumerate(tiles) for b in tiles[i + 1 :])
    return inversions % 2 == 0


if __name__ == "__main__":
    two_swapped = Sliding(3, (2, 1, 3, 4, 5, 6, 7, 8, 0))
    print("parity check says solvable:", solvable(two_swapped))
    plan, stats = breadth_first(two_swapped)
    print("breadth first says:", plan, stats)
