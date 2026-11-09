"""Exercise 3: unions of two intervals on a line. A labeling of sorted points can be cut out iff its 1s form
at most two runs."""
from itertools import product


def runs_of_ones(labels):
    return sum(1 for i, v in enumerate(labels) if v == 1 and (i == 0 or labels[i - 1] == 0))


def shattered(n, k=2):
    return all(runs_of_ones(lab) <= k for lab in product((0, 1), repeat=n))


def first_missing(n, k=2):
    return next(lab for lab in product((0, 1), repeat=n) if runs_of_ones(lab) > k)


if __name__ == "__main__":
    print(shattered(4), shattered(5), first_missing(5))
