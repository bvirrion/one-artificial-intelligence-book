class RectSum:
    """Sums over any rectangle of a 0/1 mask (rows = sequences, columns =
    positions) in O(1) per query, after O(rows x cols) to build."""

    def __init__(self, mask):
        r, c = len(mask), len(mask[0]) if mask else 0
        self.P = [[0] * (c + 1) for _ in range(r + 1)]  # P[i][j]: sum of mask[:i][:j]
        for i in range(r):
            for j in range(c):
                self.P[i + 1][j + 1] = (mask[i][j] + self.P[i][j + 1]
                                        + self.P[i + 1][j] - self.P[i][j])

    def query(self, r0, c0, r1, c1):
        """Sum of mask[r0:r1][c0:c1], half-open like slices."""
        P = self.P
        return P[r1][c1] - P[r0][c1] - P[r1][c0] + P[r0][c0]
