def longest_balanced(labels):
    """(start, end) of a longest stretch labels[start:end] holding as many 1s
    as 0s, in O(n): equal prefix balances mark a balanced stretch, and the
    first index of each balance gives the longest one ending at i."""
    first, bal, best = {0: 0}, 0, (0, 0)
    for i, y in enumerate(labels, 1):
        bal += 1 if y else -1
        if bal in first:
            if i - first[bal] > best[1] - best[0]:
                best = (first[bal], i)
        else:
            first[bal] = i  # only the first: a later one gives a shorter stretch
    return best
