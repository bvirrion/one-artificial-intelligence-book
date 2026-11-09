"""How much does a character tell you about the one d places later?"""
from pathlib import Path

import numpy as np

CORPUS = Path(__file__).resolve().parents[4] / "data" / "language-models" / "one_course_sample.txt"


def corpus_ids(n=300_000):
    text = CORPUS.read_text(encoding="utf8").lower()
    vocab = sorted(set(text))
    index = {c: i for i, c in enumerate(vocab)}
    return np.array([index[c] for c in text[:n]]), np.array([index[c] for c in text[n:n + 50_000]]), vocab


def mutual_information(a, b, k):
    """Plug-in mutual information, in bits, of two equally long arrays of ids below k."""
    joint = np.bincount(a * k + b, minlength=k * k).reshape(k, k) / a.size
    product = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    keep = joint > 0
    return (joint[keep] * np.log2(joint[keep] / product[keep])).sum()


if __name__ == "__main__":
    ids, _, vocab = corpus_ids()
    k = len(vocab)
    shuffled = np.random.default_rng(9).permutation(ids)
    for lag in (1, 2, 3, 5, 10, 50):
        print(f"lag {lag:>2}: I = {mutual_information(ids[:-lag], ids[lag:], k):.4f} bits   "
              f"shuffled text: {mutual_information(shuffled[:-lag], shuffled[lag:], k):.4f}")
