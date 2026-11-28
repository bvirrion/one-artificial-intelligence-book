import math


def uct_select(visits, value_sums, c):
    """The child to descend into: any unvisited child first (lowest index), else
    the largest mean value + c sqrt(ln N / n), ties to the lowest index."""
    for i, n in enumerate(visits):
        if n == 0:
            return i
    log_n = math.log(sum(visits))
    scores = [w / n + c * math.sqrt(log_n / n) for w, n in zip(value_sums, visits,
                                                                    strict=True)]
    return max(range(len(scores)), key=lambda i: (scores[i], -i))
