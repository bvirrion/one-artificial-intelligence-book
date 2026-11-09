"""Exercise 5: why a character model cannot see word salad, and what a model of word pairs sees."""
import contextlib
import io
import math
from collections import Counter

from _step import run
from lab.corpus import load_documents

with contextlib.redirect_stdout(io.StringIO()):
    ns = run("s08_perplexity.py")
pages, score = ns["pages"], ns["scores"]
words = [w.lower() for _, _, text in load_documents("base", "val") for w in text.split()]
pairs, singles = Counter(zip(words, words[1:], strict=False)), Counter(words)


def pair_surprise(text, k=0.1):
    """Mean bits per word of a word-bigram model with additive smoothing over the curated vocabulary."""
    w = [x.lower() for x in text.split()]
    v = len(singles) + 1
    bits = [-math.log2((pairs.get((a, b), 0) + k) / (singles.get(a, 0) + k * v))
            for a, b in zip(w, w[1:], strict=False)]
    return sum(bits) / max(1, len(bits))


prose = [p for p in pages if p["label"] == "prose" and p["text"]]
for name, measure in (("characters, bits/char", lambda p: score[p["url"]]),
                      ("word pairs, bits/word", lambda p: pair_surprise(p["text"]))):
    values = sorted(measure(p) for p in prose)
    line = values[int(0.9 * len(values))]  # a threshold that removes the worst 10 % of prose
    print(f"{name:<24} prose p90 {line:6.2f};", end="")
    for label in ("salad", "spam", "parked"):
        group = [p for p in pages if p["label"] == label and p["text"]]
        print(f"  {label} above it {sum(measure(p) > line for p in group)}/{len(group)}", end="")
    print()
