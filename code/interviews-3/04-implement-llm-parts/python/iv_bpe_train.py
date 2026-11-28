from collections import Counter

from iv_merge_vec import merge_pair


def train_bpe(piece_counts, vocab_size):
    """Byte-pair merges from a Counter of pieces (str -> count). Ids 0-255 are
    bytes; each new id merges the most frequent adjacent pair, ties to the smaller."""
    words = {tuple(p.encode("utf8")): n for p, n in piece_counts.items()}
    merges = []
    for new in range(256, vocab_size):
        pairs = Counter()
        for w, n in words.items():
            for pair in zip(w, w[1:], strict=False):
                pairs[pair] += n  # a piece seen n times contributes n per occurrence
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        words = {tuple(merge_pair(w, best, new).tolist()): n for w, n in words.items()}
    return merges
