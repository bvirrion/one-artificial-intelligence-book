"""Language identification (Book 6 ch. 4): a naive Bayes classifier on character trigrams.

Each language's model counts the character trigrams of its training text (lower case, padded with a space at each end);
a text's score under a language is the sum of the log probabilities of its trigrams, with additive smoothing. The
classifier knows only the languages it was trained on: a text in none of them still gets one, often with confidence.
"""
import math
from collections import Counter


def trigrams(text: str) -> list[str]:
    """The overlapping character trigrams of a text, lower-cased, white space collapsed, padded with spaces."""
    t = " " + " ".join(text.lower().split()) + " "
    return [t[i:i + 3] for i in range(len(t) - 2)]


class LangId:
    """Character-trigram naive Bayes over a fixed set of languages, uniform prior."""

    def __init__(self, counts: dict[str, Counter], alpha: float = 0.5):
        self.counts, self.alpha = counts, alpha
        self.totals = {lang: sum(c.values()) for lang, c in counts.items()}
        self.vocab = len(set().union(*counts.values())) + 1

    @classmethod
    def train(cls, samples: dict[str, list[str]], alpha: float = 0.5) -> "LangId":
        """samples maps a language code to its training texts."""
        return cls({lang: Counter(g for t in texts for g in trigrams(t)) for lang, texts in samples.items()}, alpha)

    def scores(self, text: str) -> dict[str, float]:
        """The log likelihood of the text under each language."""
        grams = Counter(trigrams(text))
        out = {}
        for lang, c in self.counts.items():
            denominator = math.log(self.totals[lang] + self.alpha * self.vocab)
            out[lang] = sum(n * (math.log(c.get(g, 0) + self.alpha) - denominator) for g, n in grams.items())
        return out

    def predict(self, text: str) -> tuple[str, float]:
        """The most likely language and its posterior probability under a uniform prior."""
        s = self.scores(text)
        best = max(s, key=s.get)
        return best, 1.0 / sum(math.exp(v - s[best]) for v in s.values())
