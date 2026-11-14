"""Corpus BLEU in the form Papineni et al. defined it, for one reference per reply (ch. 3)."""

import math
from collections import Counter


def ngrams(words, n):
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def bleu(replies, targets, n_max=4):
    """Corpus BLEU, one reference per reply: clipped n-gram precisions pooled over the
    corpus, their geometric mean with equal weights, and a brevity penalty when the
    replies are shorter than the references."""
    match, total = [0] * n_max, [0] * n_max
    rlen = tlen = 0
    for reply, target in zip(replies, targets, strict=True):
        r, t = reply.split(), target.split()
        rlen, tlen = rlen + len(r), tlen + len(t)
        for n in range(1, n_max + 1):
            match[n - 1] += sum((ngrams(r, n) & ngrams(t, n)).values())
            total[n - 1] += max(len(r) - n + 1, 0)
    if min(match) == 0:
        return 0.0
    log_p = sum(math.log(m / c) for m, c in zip(match, total, strict=True)) / n_max
    bp = 1.0 if rlen > tlen else math.exp(1 - tlen / rlen)
    return bp * math.exp(log_p)
