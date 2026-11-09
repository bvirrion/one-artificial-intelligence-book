import time

from s02_baseline import DEV, TRAIN, accuracy
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression


def features(words, i):
    """The word, its neighbours and its endings, as strings; the hasher maps each to one of 2^18 columns."""
    w, prev, nxt = words[i], words[i - 1] if i else "<s>", words[i + 1] if i + 1 < len(words) else "</s>"
    out = [f"w={w}", f"prev={prev}", f"next={nxt}", f"prev+w={prev}+{w}"]
    out += [f"end{k}={w[-k:]}" for k in range(1, 5)] + [f"next_end2={nxt[-2:]}", f"prev_end2={prev[-2:]}"]
    return out


HASHER = FeatureHasher(n_features=2**18, input_type="string", alternate_sign=False)


def table(sents):
    rows = [features([w for w, _ in s], i) for s in sents for i in range(len(s))]
    return HASHER.transform(rows), [t for s in sents for _, t in s]


class Discriminative:
    """Softmax regression on window features: no sequence model, every token on its own."""

    def __init__(self, train, C=10.0):
        X, y = table(train)
        self.model = LogisticRegression(C=C, max_iter=300).fit(X, y)

    def tag(self, words):
        return list(self.model.predict(HASHER.transform([features(words, i) for i in range(len(words))])))


if __name__ == "__main__":
    begin = time.perf_counter()
    model = Discriminative(TRAIN)
    fitted = time.perf_counter() - begin
    tagged = [model.tag([w for w, _ in s]) for s in DEV]
    seen = {w for s in TRAIN for w, _ in s}
    print(f"fit on {sum(map(len, TRAIN))} tokens in {fitted:.1f} s (the author's laptop, one thread)")
    unseen = accuracy(tagged, DEV, lambda w: w not in seen)
    print(f"dev accuracy {accuracy(tagged, DEV):.4f}, on unseen words {unseen:.4f}")
