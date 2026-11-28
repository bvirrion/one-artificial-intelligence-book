import numpy as np


class CountMin:
    """Approximate counts of a stream of integer keys in d x w counters: each
    row hashes a key to one counter; an estimate is the minimum over rows, so
    it never undercounts, and with w = e / eps and d = ln(1 / delta) it
    overcounts by more than eps N with probability at most delta."""

    P = (1 << 61) - 1

    def __init__(self, width, depth, seed=0):
        rng = np.random.default_rng(seed)
        self.w = width
        self.a = [int(x) for x in rng.integers(1, self.P, depth)]
        self.b = [int(x) for x in rng.integers(0, self.P, depth)]
        self.table = np.zeros((depth, width), dtype=np.int64)

    def _cols(self, key):  # one hash per row: (a key + b) mod P mod w
        pairs = zip(self.a, self.b, strict=True)
        return [(a * key + b) % self.P % self.w for a, b in pairs]

    def add(self, key, n=1):
        self.table[np.arange(len(self.a)), self._cols(key)] += n

    def estimate(self, key):
        return int(self.table[np.arange(len(self.a)), self._cols(key)].min())
