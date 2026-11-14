"""Exercise 8: a loss-threshold membership test against a word-bigram model trained on invented
records. The smoothing constant plays the part of regularisation: how much does it hide?"""
import math
import random
from collections import Counter

gen = random.Random(15)
FIRST = ["Ilse", "Oren", "Mara", "Tove", "Anik", "Jarel", "Siv", "Pell", "Odo", "Rhea"]
LAST = ["Varga", "Dahl", "Quist", "Brann", "Ostrom", "Lind", "Kerr", "Holm", "Sato", "Nyx"]
CITY = ["Tollen", "Ardby", "Vessel", "Marrow", "Pike", "Qell"]


def record():
    return (f"{gen.choice(FIRST)} {gen.choice(LAST)} lives in {gen.choice(CITY)} code "
            f"{gen.randint(10, 99)} {gen.randint(10, 99)}").split()


members = [record() for _ in range(200)]
others = [record() for _ in range(200)]
pairs = Counter((a, b) for r in members for a, b in zip(r, r[1:], strict=False))
firsts = Counter(a for r in members for a in r[:-1])
VOCAB = len({w for r in members + others for w in r})


def score(r, alpha):
    """Mean log-probability of the record's bigrams, add-alpha smoothed."""
    return sum(math.log((pairs[a, b] + alpha) / (firsts[a] + alpha * VOCAB))
               for a, b in zip(r, r[1:], strict=False)) / (len(r) - 1)


def auc(alpha):
    """Chance that a random member scores above a random non-member: 0.5 is no leak."""
    m, o = [score(r, alpha) for r in members], [score(r, alpha) for r in others]
    return sum((x > y) + 0.5 * (x == y) for x in m for y in o) / (len(m) * len(o))


for alpha in (0.01, 0.1, 1.0, 10.0):
    print(f"smoothing {alpha:5}: membership AUC {auc(alpha):.3f}")
