from collections import Counter, defaultdict

from iv_merge_vec import merge_pair


def train_bpe_fast(piece_counts, vocab_size):
    """The merges of train_bpe, without recounting every pair at every merge: keep
    the pair counts and, for each pair, the words that contain it; a merge then
    updates only the words that held the merged pair."""
    words = [list(p.encode("utf8")) for p in piece_counts]
    freq = list(piece_counts.values())
    counts, where = Counter(), defaultdict(set)
    for w, (ids, n) in enumerate(zip(words, freq, strict=True)):
        for pair in zip(ids, ids[1:], strict=False):
            counts[pair] += n
            where[pair].add(w)
    merges = []
    for new in range(256, vocab_size):
        counts = +counts  # drop pairs whose count fell to zero
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        for w in list(where.pop(best)):
            old, n = words[w], freq[w]
            for pair in zip(old, old[1:], strict=False):  # remove the word's old pairs
                counts[pair] -= n
            words[w] = merge_pair(old, best, new).tolist()
            for pair in zip(words[w], words[w][1:], strict=False):  # add its new ones
                counts[pair] += n
                where[pair].add(w)
    return merges
