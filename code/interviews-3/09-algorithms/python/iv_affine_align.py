NEG = float("-inf")


def align_score(a, b, match=2, mismatch=-1, gap_open=-3, gap_extend=-1):
    """Best global alignment score with affine gaps: a gap of length L costs
    gap_open + (L - 1) gap_extend. Three tables (Gotoh): M ends in an aligned
    pair, X in a gap in b, Y in a gap in a. O(len(a) len(b))."""
    n, m = len(a), len(b)
    M = [[NEG] * (m + 1) for _ in range(n + 1)]
    X = [[NEG] * (m + 1) for _ in range(n + 1)]
    Y = [[NEG] * (m + 1) for _ in range(n + 1)]
    M[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i and j:
                s = match if a[i - 1] == b[j - 1] else mismatch
                M[i][j] = s + max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1])
            if i:  # a[i - 1] against a gap: open one, or extend the last
                X[i][j] = max(M[i - 1][j] + gap_open, Y[i - 1][j] + gap_open,
                              X[i - 1][j] + gap_extend)
            if j:
                Y[i][j] = max(M[i][j - 1] + gap_open, X[i][j - 1] + gap_open,
                              Y[i][j - 1] + gap_extend)
    return max(M[n][m], X[n][m], Y[n][m])
