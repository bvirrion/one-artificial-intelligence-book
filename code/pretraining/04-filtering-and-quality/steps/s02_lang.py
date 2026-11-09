import math
from collections import Counter

from lab.corpus import LANGUAGES, load_language


def trigrams(text):
    """Overlapping character trigrams, lower-cased, white space collapsed, padded with a space at each end."""
    t = " " + " ".join(text.lower().split()) + " "
    return [t[i:i + 3] for i in range(len(t) - 2)]


class LangId:
    """Naive Bayes on character trigrams, one model per language, additive smoothing, uniform prior."""

    def __init__(self, samples, alpha=0.5):
        self.counts = {lang: Counter(g for t in texts for g in trigrams(t)) for lang, texts in samples.items()}
        self.totals = {lang: sum(c.values()) for lang, c in self.counts.items()}
        self.vocab, self.alpha = len(set().union(*self.counts.values())) + 1, alpha

    def predict(self, text):
        """The most likely language and its posterior probability."""
        grams = Counter(trigrams(text))
        scores = {}
        for lang, c in self.counts.items():
            norm = math.log(self.totals[lang] + self.alpha * self.vocab)
            scores[lang] = sum(n * (math.log(c.get(g, 0) + self.alpha) - norm) for g, n in grams.items())
        best = max(scores, key=scores.get)
        return best, 1 / sum(math.exp(s - scores[best]) for s in scores.values())


paragraphs = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
cut = int(0.8 * len(paragraphs["en"]))  # the same paragraphs in every language: train on the first 80 %
model = LangId({lang: p[:cut] for lang, p in paragraphs.items()})
print(f"{len(paragraphs['en'])} paragraphs per language, {cut} to train, {model.vocab - 1:,} distinct trigrams")
for lang, p in paragraphs.items():
    right = sum(model.predict(t)[0] == lang for t in p[cut:])
    print(f"  {lang}: {right} of {len(p) - cut} held-out paragraphs right")
