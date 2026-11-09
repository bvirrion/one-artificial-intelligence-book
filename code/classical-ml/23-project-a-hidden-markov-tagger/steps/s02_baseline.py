from collections import Counter, defaultdict

import numpy as np
from s01_grammar import generate

CORPUS = generate(6000)
TRAIN, DEV, TEST = CORPUS[:4000], CORPUS[4000:5000], CORPUS[5000:]  # the test split is read once, in s11


def accuracy(tagged, gold, only=None):
    """Share of tokens tagged right; only, if given, picks tokens by word."""
    pairs = [(p, t) for ps, s in zip(tagged, gold, strict=True) for p, (w, t) in zip(ps, s, strict=True)
             if only is None or only(w)]
    return float(np.mean([p == t for p, t in pairs]))


class MostFrequentTag:
    def __init__(self, train):
        self.counts = defaultdict(Counter)
        for s in train:
            for w, t in s:
                self.counts[w][t] += 1
        self.fallback = Counter(t for s in train for _, t in s).most_common(1)[0][0]  # for words never seen

    def tag(self, words):
        return [self.counts[w].most_common(1)[0][0] if w in self.counts else self.fallback for w in words]


if __name__ == "__main__":
    model = MostFrequentTag(TRAIN)
    tagged = [model.tag([w for w, _ in s]) for s in DEV]
    seen = model.counts.__contains__
    unseen = 1 - np.mean([seen(w) for s in DEV for w, _ in s])
    print(f"dev: {sum(map(len, DEV))} tokens; never seen in training: {unseen:.3f}")
    print(f"most frequent tag: {accuracy(tagged, DEV):.4f} on dev; {accuracy(tagged, DEV, lambda w: not seen(w)):.4f}"
          f" on unseen words (all called {model.fallback})")
    many = {w for w, c in model.counts.items() if len(c) > 1}
    print(f"words seen with several tags: {accuracy(tagged, DEV, lambda w: w in many):.4f}")
