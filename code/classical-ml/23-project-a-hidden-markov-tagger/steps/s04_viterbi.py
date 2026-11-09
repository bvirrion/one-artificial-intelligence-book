import numpy as np
from s02_baseline import DEV, TRAIN, accuracy


class HMM:
    """Transition and emission tables counted from tagged sentences, with add-alpha smoothing."""

    def __init__(self, train, alpha=0.1):
        self.tags = sorted({t for s in train for _, t in s})
        self.words = sorted({w for s in train for w, _ in s})
        self.t_ix = {t: i for i, t in enumerate(self.tags)}
        self.w_ix = {w: i for i, w in enumerate(self.words)}  # index len(words): any word never seen
        K, V = len(self.tags), len(self.words)
        trans, emit = np.full((K + 1, K), alpha), np.full((K, V + 1), alpha)  # row K of trans: sentence start
        for s in train:
            prev = K
            for w, t in s:
                trans[prev, self.t_ix[t]] += 1
                emit[self.t_ix[t], self.w_ix[w]] += 1
                prev = self.t_ix[t]
        self.log_trans = np.log(trans / trans.sum(1, keepdims=True))
        self.log_emit = np.log(emit / emit.sum(1, keepdims=True))

    def obs(self, words):
        return [self.w_ix.get(w, len(self.words)) for w in words]

    def emissions(self, words):
        """log P(word | tag) for each word: a (tokens, tags) array."""
        return self.log_emit[:, self.obs(words)].T

    def tag(self, words):
        """Viterbi in logarithms: the most probable tag sequence."""
        e = self.emissions(words)
        score, back = self.log_trans[-1] + e[0], []
        for row in e[1:]:
            cand = score[:, None] + self.log_trans[:-1]  # cand[i, j]: best path ending in i, then i -> j
            back.append(cand.argmax(0))
            score = cand.max(0) + row
        path = [int(score.argmax())]
        for b in reversed(back):
            path.append(int(b[path[-1]]))
        return [self.tags[i] for i in reversed(path)]


if __name__ == "__main__":
    for alpha in (1.0, 0.1, 0.01, 0.001):
        model = HMM(TRAIN, alpha)
        tagged = [model.tag([w for w, _ in s]) for s in DEV]
        print(f"alpha {alpha:g}: dev accuracy {accuracy(tagged, DEV):.4f},"
              f" on unseen words {accuracy(tagged, DEV, lambda w, seen=model.w_ix: w not in seen):.4f}")
    hmm = HMM(TRAIN)
    p = np.exp(hmm.log_trans[hmm.t_ix["DET"]])
    print("after DET:", ", ".join(f"{hmm.tags[i]} {p[i]:.3f}" for i in np.argsort(-p)[:3]))
    for w in ("light", "back"):
        e = np.exp(hmm.log_emit[:, hmm.w_ix[w]])
        print(f"P({w} | tag):", ", ".join(f"{hmm.tags[i]} {e[i]:.4f}" for i in np.argsort(-e)[:3]))
    unseen = np.exp(hmm.log_emit[:, -1])
    print("P(a word never seen | tag):")
    for i in (0, 6):
        print("   ", ", ".join(f"{t} {u:.1e}" for t, u in zip(hmm.tags[i:i + 6], unseen[i:i + 6], strict=True)))
