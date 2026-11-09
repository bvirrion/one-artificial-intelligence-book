import numpy as np
from s02_baseline import DEV, TRAIN, accuracy
from s04_viterbi import HMM


class RawHMM(HMM):
    """The same Viterbi with probabilities multiplied instead of log-probabilities added."""

    def tag(self, words):
        trans, e = np.exp(self.log_trans), np.exp(self.emissions(words))
        score, back = trans[-1] * e[0], []
        for row in e[1:]:
            cand = score[:, None] * trans[:-1]
            back.append(cand.argmax(0))
            score = cand.max(0) * row
        self.final = score.max()  # kept to show the underflow
        path = [int(score.argmax())]
        for b in reversed(back):
            path.append(int(b[path[-1]]))
        return [self.tags[i] for i in reversed(path)]


if __name__ == "__main__":
    logs, raw = HMM(TRAIN), RawHMM(TRAIN)
    for k in (1, 5, 20, 50):  # k dev sentences run together, as when a paragraph is never split
        paras = [sum(DEV[i:i + k], []) for i in range(0, 1000, k)]
        tagged, zero = [], []
        for p in paras:
            tagged.append(raw.tag([w for w, _ in p]))
            zero.append(raw.final == 0.0)
        good = accuracy([logs.tag([w for w, _ in p]) for p in paras], paras)
        print(f"{k:2d} sentences at a time: raw {accuracy(tagged, paras):.4f}, logs {good:.4f};"
              f" best path probability exactly 0 for {np.mean(zero):.2f} of them")
