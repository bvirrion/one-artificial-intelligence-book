"""Exercise 1: the UCB1 index of each child of a root, by hand, at c = sqrt(2)."""
import math

children = {"a": (3.0, 5), "b": (1.0, 2), "c": (0.5, 1)}  # move: (total result, visits)
n = sum(v for _, v in children.values())
for move, (total, visits) in children.items():
    index = total / visits + math.sqrt(2 * math.log(n) / visits)
    print(f"{move}: mean {total / visits:.3f} + sqrt(2 ln {n} / {visits}) = {index:.3f}")
