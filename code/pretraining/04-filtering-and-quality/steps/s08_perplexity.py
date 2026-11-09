import json
import math
import statistics
from collections import Counter

from lab.corpus import load_documents
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"


class CharNgram:
    """Character n-grams of curated text, additive smoothing over 256 symbols; scores in bits per character."""

    def __init__(self, texts, n=4, k=0.1):
        self.n, self.k, self.grams, self.contexts = n, k, Counter(), Counter()
        for text in texts:
            t = "\x02" * (n - 1) + text
            for i in range(len(t) - n + 1):
                self.grams[t[i:i + n]] += 1
                self.contexts[t[i:i + n - 1]] += 1

    def bits_per_char(self, text):
        t = "\x02" * (self.n - 1) + text
        surprise = sum(-math.log2((self.grams.get(t[i:i + self.n], 0) + self.k)
                                  / (self.contexts.get(t[i:i + self.n - 1], 0) + 256 * self.k))
                       for i in range(len(text)))
        return surprise / len(text) if text else math.inf


curated = [text for _, _, text in load_documents("base", "val")]  # the books' held-out chapters, as a reference
model = CharNgram(curated)
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
scores = {p["url"]: model.bits_per_char(p["text"]) for p in pages}
(OUT / "perplexity.json").write_text(json.dumps({u: s if s < math.inf else None for u, s in scores.items()}))
print(f"a 4-gram model of {sum(map(len, curated)):,} characters of curated text; bits per character:")
print(f"{'pages':<11}{'n':>5}{'p10':>7}{'median':>8}{'p90':>7}")
for label in ("prose", "tag", "salad", "parked", "spam", "quiz", "fr", "lorem", "nl", "es", "pt", "listing", "code",
              "directory", "id", "gibberish", "hi", "ar"):
    s = [scores[p["url"]] for p in pages if p["label"] == label and p["text"]]
    q = statistics.quantiles(s, n=10)
    print(f"{label:<11}{len(s):5d}{q[0]:7.2f}{statistics.median(s):8.2f}{q[-1]:7.2f}")
