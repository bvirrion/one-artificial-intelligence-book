from collections import Counter

import numpy as np
from s02_baseline import TEST, TRAIN, MostFrequentTag, accuracy
from s06_suffixes import HMM, SuffixHMM
from s08_discriminative import Discriminative
from s10_curves import tag_all

if __name__ == "__main__":
    words = [[w for w, _ in s] for s in TEST]
    disc = Discriminative(TRAIN)
    runs = {"most frequent tag": [MostFrequentTag(TRAIN).tag(w) for w in words],
            "HMM": [HMM(TRAIN).tag(w) for w in words], "HMM with suffixes": [SuffixHMM(TRAIN).tag(w) for w in words],
            "window softmax": [list(t) for t in tag_all(disc, TEST)]}
    print(f"test split, read once: {len(TEST)} sentences, {sum(map(len, TEST))} tokens")
    for name, tagged in runs.items():
        print(f"{name:18s} {accuracy(tagged, TEST):.4f}")
    right = {name: np.array([np.mean([p == t for p, (_, t) in zip(ps, s, strict=True)]) * len(s)
                             for ps, s in zip(tagged, TEST, strict=True)]) for name, tagged in runs.items()}
    sizes, rng = np.array([len(s) for s in TEST]), np.random.default_rng(0)
    diffs = []
    for _ in range(2000):  # resample whole sentences: tokens of one sentence are not independent
        i = rng.integers(0, len(TEST), len(TEST))
        diffs.append((right["HMM with suffixes"][i].sum() - right["window softmax"][i].sum()) / sizes[i].sum())
    print(f"HMM with suffixes minus window softmax: {np.mean(diffs):.4f}, 95% interval"
          f" [{np.percentile(diffs, 2.5):.4f}, {np.percentile(diffs, 97.5):.4f}]")
    errors = Counter((t, p) for ps, s in zip(runs["HMM with suffixes"], TEST, strict=True)
                     for p, (_, t) in zip(ps, s, strict=True) if p != t)
    print("commonest errors of the HMM with suffixes, true -> tagged:")
    print("   ", ", ".join(f"{t}->{p} {c}" for (t, p), c in errors.most_common(5)))
