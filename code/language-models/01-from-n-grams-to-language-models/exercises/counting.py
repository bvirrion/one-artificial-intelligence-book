"""Shared by this chapter's exercises and figures: the counting model of the steps, as functions."""
import math
from collections import Counter

from lab.data import DATA


def load():
    text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
    cut = int(0.9 * len(text))
    return text[:cut], text[cut:], sorted(set(text))


def fit(text, n):
    table: dict[str, Counter] = {}
    for i in range(n - 1, len(text)):
        table.setdefault(text[i - n + 1 : i], Counter())[text[i]] += 1
    return table, {context: sum(c.values()) for context, c in table.items()}


def perplexity(sample, n, fitted, k, v):
    table, totals = fitted
    empty, loss, m = Counter(), 0.0, len(sample) - n + 1
    for i in range(n - 1, len(sample)):
        context = sample[i - n + 1 : i]
        loss -= math.log((table.get(context, empty)[sample[i]] + k) / (totals.get(context, 0) + k * v))
    return math.exp(loss / m)
