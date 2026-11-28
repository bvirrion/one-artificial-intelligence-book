import bisect


class RangeStore:
    """Allocated block ranges as disjoint, non-touching half-open intervals,
    kept in a sorted flat list [s0, e0, s1, e1, ...]: a position's index
    parity says whether it lies inside a range."""

    def __init__(self):
        self.b = []

    def add(self, lo, hi):
        i, j = bisect.bisect_left(self.b, lo), bisect.bisect_right(self.b, hi)
        self.b[i:j] = ([lo] if i % 2 == 0 else []) + ([hi] if j % 2 == 0 else [])

    def remove(self, lo, hi):
        i, j = bisect.bisect_left(self.b, lo), bisect.bisect_right(self.b, hi)
        self.b[i:j] = ([lo] if i % 2 == 1 else []) + ([hi] if j % 2 == 1 else [])

    def covers(self, lo, hi):
        """Is all of [lo, hi) allocated?"""
        i, j = bisect.bisect_right(self.b, lo), bisect.bisect_left(self.b, hi)
        return i == j and i % 2 == 1

    def ranges(self):
        return list(zip(self.b[::2], self.b[1::2], strict=True))
