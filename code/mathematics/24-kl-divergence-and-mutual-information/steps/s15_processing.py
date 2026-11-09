"""A function of the next character can't tell you more about the previous one."""
import numpy as np
from s09_lags import corpus_ids, mutual_information

ids, _, vocab = corpus_ids()
k = len(vocab)


def kind(c):
    return 0 if c in "aeiou" else 1 if c.isalpha() else 2 if c == " " else 3


f = np.array([kind(c) for c in vocab])
previous, following = ids[:-1], ids[1:]
print(f"I(previous; next)        = {mutual_information(previous, following, k):.4f} bits")
print(f"I(previous; kind(next))  = {mutual_information(previous, f[following], k):.4f} bits")
print(f"I(kind(previous); kind(next)) = {mutual_information(f[previous], f[following], 4):.4f} bits")
shuffled = np.random.default_rng(15).permutation(following)
print(f"I(previous; next), next shuffled = {mutual_information(previous, shuffled, k):.4f} bits")
