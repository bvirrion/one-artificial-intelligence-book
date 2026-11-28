M, B = (1 << 61) - 1, 131


def repeated(s, L):
    """Start of a substring of length L occurring at least twice, or None.
    Rolling hashes find candidates; a direct comparison confirms them."""
    if L == 0:
        return 0
    top, h, seen = pow(B, L, M), 0, {}
    for i, ch in enumerate(s):
        h = (h * B + ord(ch)) % M
        if i >= L:
            h = (h - ord(s[i - L]) * top) % M
        if i >= L - 1:
            for j in seen.setdefault(h, []):
                if s[j:j + L] == s[i - L + 1:i + 1]:  # never trust a hash alone
                    return j
            seen[h].append(i - L + 1)
    return None


def longest_repeat(s):
    """A longest substring occurring at least twice (possibly overlapping):
    binary search on its length, since a repeat of length L contains one
    of length L - 1. O(n log n) expected."""
    lo, hi = 0, len(s) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if repeated(s, mid) is not None else (lo, mid - 1)
    j = repeated(s, lo)
    return s[j:j + lo]
