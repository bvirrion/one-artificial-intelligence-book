"""Entropy of the next character given the previous ones, counted on the text itself."""
from collections import Counter

import numpy as np
from s09_lags import CORPUS


def block_entropy(text, n):
    """Entropy in bits of the n-character blocks of the text."""
    counts = np.array(list(Counter(text[i:i + n] for i in range(len(text) - n + 1)).values()), dtype=float)
    p = counts / counts.sum()
    return -(p * np.log2(p)).sum()


if __name__ == "__main__":
    text = CORPUS.read_text(encoding="utf8").lower()[:300_000]
    blocks = [0.0] + [block_entropy(text, n) for n in range(1, 7)]
    for back in range(6):
        print(f"{back} characters back: H = {blocks[back + 1] - blocks[back]:.4f} bits per character")
