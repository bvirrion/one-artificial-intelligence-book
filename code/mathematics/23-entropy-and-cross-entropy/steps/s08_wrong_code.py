"""A code built for one text, used on another: the cost is the cross-entropy."""
import lzma
from collections import Counter
from pathlib import Path

import numpy as np
from s05_corpus import CORPUS, bits, frequencies, load
from s06_huffman import huffman

CODE = Path(CORPUS).with_name("code_sample.txt.xz")


def table(text, symbols):
    """Frequencies over the given symbols, one added to every count. Other characters are dropped."""
    counts = Counter(text)
    c = np.array([counts[s] + 1 for s in symbols], dtype=float)
    return c / c.sum()


def cross_entropy_bits(p, q):
    return -(p * np.log2(q)).sum()


if __name__ == "__main__":
    prose = load()
    program = lzma.open(CODE, "rt", encoding="ascii").read()[:300_000].lower()
    symbols, p = frequencies(prose)
    q = table(program, symbols)
    for name, model in (("prose", p), ("Python", q)):
        code = huffman(symbols, model)
        mean = sum(pi * len(code[s]) for s, pi in zip(symbols, p, strict=True))
        print(f"code built on {name:>6}: {mean:.4f} bits per prose character")
    print(f"H(p) = {bits(p):.4f}   H(p, q) = {cross_entropy_bits(p, q):.4f}")
    print(f"{len(symbols)} symbols; ' ' in Python {q[symbols.index(' ')]:.4f}, in prose {p[symbols.index(' ')]:.4f}")
