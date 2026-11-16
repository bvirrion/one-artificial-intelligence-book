"""Is it copying? For each tune a model writes, the nearest training tune by edit distance on
events. The model of s04 (4,000 training tunes) against the same model trained on 20 tunes
only (cached run "few"); both checked with the music tests."""

import gen
import lms
import music
import numpy as np


def nearest(sample, train):
    """Smallest edit distance from sample to any row of train (N, L), padded with -1: one
    dynamic-programming row per token of sample, all training tunes at once."""
    lengths = (train >= 0).sum(1)
    row = np.tile(np.arange(train.shape[1] + 1), (len(train), 1))
    for i, tok in enumerate(sample, 1):
        new = np.empty_like(row)
        new[:, 0] = i
        for j in range(1, train.shape[1] + 1):
            cost = (train[:, j - 1] != tok).astype(int)
            keep = np.minimum(row[:, j] + 1, new[:, j - 1] + 1)
            new[:, j] = np.minimum(keep, row[:, j - 1] + cost)
        row = new
    return int(row[np.arange(len(train)), lengths].min())


def table(n):
    seqs = [music.events(music.tune(i)[1]) for i in range(n)]
    out = np.full((n, max(map(len, seqs))), -1)
    for k, s in enumerate(seqs):
        out[k, : len(s)] = s
    return out


if __name__ == "__main__":
    print("trained on   copies   nearest distance (mean)   all three tests")
    for name, n in (("events", 4000), ("few", 20)):
        model, train = lms.lm(name)[0], table(n)
        samples = [gen.sample_events(model, 5000 + i) for i in range(50)]
        dist = [nearest(s, train) for s in samples]
        r = gen.score_events(samples)[1]
        print(f"{n:6,d} tunes  {sum(d == 0 for d in dist):3d}/50   {np.mean(dist):23.1f}"
              f"   {r[3]:14.1f}%")
