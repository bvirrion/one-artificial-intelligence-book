def pair_pack(lengths, L):
    """Fewest rows of L tokens, each holding one or two sequences, for sequences
    of the given lengths (each at most L). Sort, then pair the longest with
    the shortest whenever they fit: O(n log n)."""
    s = sorted(lengths)
    lo, hi, rows = 0, len(s) - 1, 0
    while lo <= hi:
        if lo < hi and s[lo] + s[hi] <= L:
            lo += 1  # the shortest rides along with the longest
        hi -= 1
        rows += 1
    return rows
