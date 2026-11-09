import numpy as np
from s02_baseline import TRAIN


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


if __name__ == "__main__":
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
