from collections import Counter


def duplicate_pairs(hashes):
    """Number of pairs i < j of examples with the same content hash, in O(n):
    a group of c equal hashes holds c (c - 1) / 2 pairs."""
    return sum(c * (c - 1) // 2 for c in Counter(hashes).values())
