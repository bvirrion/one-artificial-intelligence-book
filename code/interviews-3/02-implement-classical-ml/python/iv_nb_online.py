import math
from collections import Counter, defaultdict


class OnlineNB:
    """Multinomial naive Bayes trained one document at a time, with a
    vocabulary that grows as new words arrive."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.vocab = set()
        self.docs = Counter()  # class -> documents
        self.tokens = Counter()  # class -> tokens
        self.counts = defaultdict(Counter)  # class -> word -> count

    def partial_fit(self, words, c):
        self.docs[c] += 1
        self.tokens[c] += len(words)
        self.counts[c].update(words)
        self.vocab.update(words)

    def log_joint(self, words):
        """log P(c) + sum of log P(w | c), from the counts as they are now:
        the vocabulary size V in the denominator changes as words arrive."""
        V, n = len(self.vocab), sum(self.docs.values())
        known = [w for w in words if w in self.vocab]  # no class has seen the rest
        out = {}
        for c in self.docs:
            denom = math.log(self.tokens[c] + self.alpha * V)
            out[c] = math.log(self.docs[c] / n) + sum(
                math.log(self.counts[c][w] + self.alpha) - denom for w in known
            )
        return out
