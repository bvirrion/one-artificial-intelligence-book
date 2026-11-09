"""The weekend problem: how large does a cosine get by chance?"""
import importlib.util
from pathlib import Path

import numpy as np


def cosines(rng, pairs, d):
    a, b = rng.normal(size=(pairs, d)), rng.normal(size=(pairs, d))
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def largest_of_candidates(rng, d, candidates, repeats=20):
    """The largest cosine between one query and many random candidates, averaged over repeats."""
    tops = []
    for _ in range(repeats):
        q = rng.normal(size=d)
        q /= np.linalg.norm(q)
        c = rng.normal(size=(candidates, d))
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        tops.append((c @ q).max())
    return float(np.mean(tops))


def positive_cosines(rng, pairs, d):
    a, b = rng.uniform(size=(pairs, d)), rng.uniform(size=(pairs, d))
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def table_cosines(word_table, above=0.641):
    """Spread of the word table's cosines over all pairs, and the fraction above a value."""
    _, _, table = word_table.build()
    norms = np.linalg.norm(table, axis=1)
    unit = table[norms > 0] / norms[norms > 0][:, None]
    off = (unit @ unit.T)[np.triu_indices(len(unit), k=1)]
    return float(off.std()), float((off > above).mean())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("d = 768: 1/sqrt(d) =", 1 / 768**0.5)
    cos = cosines(rng, 20_000, 768)
    print("mean", cos.mean(), "std", cos.std())
    print("mean of squares, 1/d:", (cos**2).mean(), 1 / 768)
    s = cos.std()
    for k in (1, 2, 3, 4):
        print(f"beyond {k}/sqrt(d) in size:", (np.abs(cos) > k / 768**0.5).mean())
    for n in (100, 1_000, 10_000, 100_000):
        top = largest_of_candidates(rng, 768, n)
        print(f"largest of {n} candidates: {top:.3f}, in units of 1/sqrt(d): {top * 768**0.5:.2f}")
    pos = positive_cosines(rng, 20_000, 768)
    print("positive vectors: mean", pos.mean(), "std", pos.std())
    print("d = 2: mean of squares", (cosines(rng, 20_000, 2) ** 2).mean(), "std", cosines(rng, 20_000, 2).std())
    uniform_a, uniform_b = rng.uniform(size=(20_000, 768)) - 0.5, rng.uniform(size=(20_000, 768)) - 0.5
    centred = (uniform_a * uniform_b).sum(axis=1) / (
        np.linalg.norm(uniform_a, axis=1) * np.linalg.norm(uniform_b, axis=1))
    print("centred uniform: mean", centred.mean(), "std", centred.std())
    spec = importlib.util.spec_from_file_location("mth02_word_table_r", Path(__file__).with_name("word_table.py"))
    word_table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(word_table)
    print("table:", table_cosines(word_table))
