"""The chapter's word table as a function, for the exercises."""
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]


def build(first_context=50, n_contexts=500, vocab_size=2000, window=2):
    text = (ROOT / "data/language-models/one_course_sample.txt").read_text(encoding="utf8")
    words = re.findall(r"[a-z]+", text.lower())
    vocab = [w for w, _ in Counter(words).most_common(vocab_size)]
    index = {w: i for i, w in enumerate(vocab)}
    column = {w: i for i, w in enumerate(vocab[first_context : first_context + n_contexts])}
    table = np.zeros((vocab_size, n_contexts))
    for t, w in enumerate(words):
        if w in index:
            for c in words[max(0, t - window) : t] + words[t + 1 : t + window + 1]:
                if c in column:
                    table[index[w], column[c]] += 1
    return vocab, index, table


def nearest(query, scores, vocab, n=5):
    return [vocab[i] for i in np.argsort(-scores) if vocab[i] != query][:n]
