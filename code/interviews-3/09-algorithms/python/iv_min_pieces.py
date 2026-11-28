def min_pieces(text, vocab):
    """Fewest vocabulary pieces that concatenate to text, as a list, or None.
    best[i] is the fewest pieces for text[:i]; O(n x longest piece)."""
    longest = max(map(len, vocab), default=0)
    best, back = [0] + [None] * len(text), [0] * (len(text) + 1)
    for i in range(1, len(text) + 1):
        for k in range(1, min(longest, i) + 1):
            if best[i - k] is not None and text[i - k:i] in vocab:
                if best[i] is None or best[i - k] + 1 < best[i]:
                    best[i], back[i] = best[i - k] + 1, k
    if best[-1] is None:
        return None
    pieces, i = [], len(text)
    while i:
        pieces.append(text[i - back[i]:i])
        i -= back[i]
    return pieces[::-1]
