"""Exercise 2: the parity check against the table of every reachable state."""
import itertools

import common  # noqa: F401
from s02_eight import Sliding
from s03_table import exact_distances
from s04_unsolvable import solvable


def compare():
    distance = exact_distances()
    agree = total = 0
    for tiles in itertools.permutations(range(9)):
        total += 1
        agree += solvable(Sliding(3, tiles)) == (tiles in distance)
    return agree, total, len(distance)


if __name__ == "__main__":
    print(compare())
