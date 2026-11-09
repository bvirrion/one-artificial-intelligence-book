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
print(f"{'length':>8}" + "".join(f"{lang:>6}" for lang in LANGUAGES) + "   all")
confusion = Counter()
for length in (10, 20, 40, 80, 100_000):
    right = Counter()
    for lang, p in paragraphs.items():
        for text in p[cut:]:
            guess = model.predict(text[:length])[0]
            right[lang] += guess == lang
            confusion[length, lang, guess] += guess != lang
    held = len(paragraphs["en"]) - cut
    shown = "all" if length > 1000 else str(length)
    print(f"{shown:>8}" + "".join(f"{right[lang] / held:6.2f}" for lang in LANGUAGES)
          + f"{sum(right.values()) / held / len(LANGUAGES):6.3f}")
print("most frequent errors at 20 characters:", [(f"{a}->{b}", n) for (n_, a, b), n
                                                 in confusion.most_common() if n_ == 20][:5])
always = [i for i in range(cut, len(paragraphs["en"])) if model.predict(paragraphs["fr"][i])[0] != "fr"]
text = paragraphs["fr"][always[0]]
print(f"the paragraph every language gets wrong: {ascii(text)}, called {model.predict(text)}")
