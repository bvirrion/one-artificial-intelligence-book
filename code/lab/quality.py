"""Quality filtering (Book 6 ch. 4): document features, a character n-gram perplexity score, threshold rules, audits.

A filter is a function from a document to (keep, reason). An audit runs it over labelled documents and reports, for
each label, how many it removed, with a Wilson interval, so that what a filter removes from the text you wanted is a
number with an error bar, not an impression.
"""
import math
import re
from collections import Counter

STOP_WORDS = frozenset("the of and to a in is that it for as with on are be by this was or from at an which its not "
                       "but they has have we can their one more than when so if these all also there".split())


def features(text: str) -> dict[str, float]:
    """Cheap per-document features. An empty or blank document gives zeros, never a division by zero."""
    chars = len(text)
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    seen = Counter(" ".join(line.split()) for line in lines)
    return {
        "chars": chars,
        "letters": sum(c.isalpha() for c in text) / max(1, chars),
        "digits": sum(c.isdigit() for c in text) / max(1, chars),
        "word_length": sum(len(w) for w in words) / max(1, len(words)),
        "line_length": sum(len(line) for line in lines) / max(1, len(lines)),
        "stop_words": sum(w.lower().strip(".,;:!?()\"'") in STOP_WORDS for w in words) / max(1, len(words)),
        "repeated_lines": sum(n for n in seen.values() if n > 1) / max(1, len(lines)),
        "distinct_words": len({w.lower() for w in words}) / max(1, len(words)),
    }


class CharNgram:
    """A character n-gram model with additive smoothing over bytes; scores in bits per character."""

    def __init__(self, n: int = 4, k: float = 0.1):
        self.n, self.k = n, k
        self.grams: Counter = Counter()
        self.contexts: Counter = Counter()

    def train(self, texts) -> "CharNgram":
        for text in texts:
            t = "\x02" * (self.n - 1) + text
            for i in range(len(t) - self.n + 1):
                self.grams[t[i:i + self.n]] += 1
                self.contexts[t[i:i + self.n - 1]] += 1
        return self

    def bits_per_char(self, text: str) -> float:
        """The model's mean surprise on the text; an empty text scores infinity."""
        if not text:
            return math.inf
        t = "\x02" * (self.n - 1) + text
        total = 0.0
        for i in range(len(text)):
            gram = t[i:i + self.n]
            total -= math.log2((self.grams.get(gram, 0) + self.k) / (self.contexts.get(gram[:-1], 0) + 256 * self.k))
        return total / len(text)


def perplexity_score(text: str, table: CharNgram) -> float:
    """Bits per character of a text under a model of curated text: lower looks more like the curated text."""
    return table.bits_per_char(text)


class QualityFilter:
    """Threshold rules on features: thresholds maps a feature to (low, high); None means no bound on that side."""

    def __init__(self, thresholds: dict[str, tuple[float | None, float | None]]):
        self.thresholds = thresholds

    def keep(self, text: str) -> tuple[bool, str]:
        f = features(text)
        for name, (low, high) in self.thresholds.items():
            if low is not None and f[name] < low:
                return False, f"{name} < {low}"
            if high is not None and f[name] > high:
                return False, f"{name} > {high}"
        return True, "kept"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval for a proportion of k in n, at about 95 % for z = 1.96."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def audit(keep, labelled) -> dict[str, dict]:
    """Per label: documents seen, removed, removal rate and its Wilson interval. keep(doc) -> (bool, reason)."""
    seen, removed, reasons = Counter(), Counter(), {}
    for text, label in labelled:
        ok, why = keep(text)
        seen[label] += 1
        if not ok:
            removed[label] += 1
            reasons.setdefault(label, Counter())[re.sub(r"[\d.]+$", "", why)] += 1
    return {label: {"seen": n, "removed": removed[label], "rate": removed[label] / n,
                    "interval": wilson(removed[label], n), "reasons": reasons.get(label, Counter())}
            for label, n in seen.items()}
