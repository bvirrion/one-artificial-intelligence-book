from collections import Counter


def window_anagrams(tokens, pattern):
    """Start positions of the windows of len(pattern) tokens holding exactly
    the pattern's multiset, in O(n): counts slide, and `diff` tracks how many
    token types still disagree."""
    m, need = len(pattern), Counter(pattern)
    have, out = Counter(), []
    diff = len(need)
    for i, t in enumerate(tokens):
        changes = [(t, 1)] + ([(tokens[i - m], -1)] if i >= m else [])
        for tok, step in changes:  # the token entering, and the one leaving
            before = have[tok] == need[tok]
            have[tok] += step
            after = have[tok] == need[tok]
            diff += before - after
        if i >= m - 1 and diff == 0:
            out.append(i - m + 1)
    return out
