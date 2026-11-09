"""The characters of our own corpus: how many bits does each one need?"""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import xlogy

CORPUS = Path(__file__).resolve().parents[4] / "data" / "language-models" / "one_course_sample.txt"


def load(n=300_000, lower=True):
    text = CORPUS.read_text(encoding="utf8")[:n]
    return text.lower() if lower else text


def frequencies(text):
    counts = Counter(text)
    symbols = sorted(counts)
    return symbols, np.array([counts[s] for s in symbols]) / len(text)


def bits(p):
    return -xlogy(p, p).sum() / np.log(2)


if __name__ == "__main__":
    for lower in (True, False):
        symbols, p = frequencies(load(lower=lower))
        name = "lower-cased" if lower else "case kept"
        print(f"{name}: {len(symbols)} symbols, entropy {bits(p):.4f} bits per character, "
              f"against {np.log2(len(symbols)):.4f} for {len(symbols)} equally likely symbols")
    symbols, p = frequencies(load())
    top = np.argsort(p)[::-1][:6]
    print("most frequent:", ", ".join(f"{symbols[i]!r} {p[i]:.4f}" for i in top))
