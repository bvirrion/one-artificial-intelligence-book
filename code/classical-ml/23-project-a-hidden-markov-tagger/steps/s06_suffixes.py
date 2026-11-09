from collections import Counter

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


class SuffixHMM(HMM):
    """For words never seen, guess the tag from the word's ending, learned on the rare training words."""

    def __init__(self, train, alpha=0.1, longest=4, rare=2):
        super().__init__(train, alpha)
        freq = Counter(w for s in train for w, _ in s)
        self.by_suffix = {}
        for s in train:
            for w, t in s:
                if freq[w] <= rare:  # rare words look most like the words a test set will bring
                    for k in range(1, longest + 1):
                        self.by_suffix.setdefault(w[-k:], Counter())[t] += 1
        prior = Counter(t for s in train for _, t in s)
        self.log_prior = np.log(np.array([prior[t] for t in self.tags]) / sum(prior.values()))
        self.longest = longest

    def emissions(self, words):
        e = super().emissions(words)
        for i, w in enumerate(words):
            end = next((w[-k:] for k in range(self.longest, 0, -1) if w[-k:] in self.by_suffix), None)
            if w not in self.w_ix and end is not None:  # no known ending: keep the smoothed counts
                c = self.by_suffix[end]
                p = (np.array([c[t] for t in self.tags]) + 0.1) / (sum(c.values()) + 0.1 * len(self.tags))
                e[i] = np.log(p) - self.log_prior  # P(word | tag), up to a factor that is the same for every tag
        return e


if __name__ == "__main__":
    for name, model in (("counts only", HMM(TRAIN)), ("with suffixes", SuffixHMM(TRAIN))):
        tagged = [model.tag([w for w, _ in s]) for s in DEV]
        print(f"{name:14s}: dev accuracy {accuracy(tagged, DEV):.4f},"
              f" on unseen words {accuracy(tagged, DEV, lambda w, seen=model.w_ix: w not in seen):.4f}")
    model = SuffixHMM(TRAIN)
    for end in ("ness", "ens", "ly"):
        print(f"rare words ending in -{end}:", dict(model.by_suffix[end].most_common(3)))
