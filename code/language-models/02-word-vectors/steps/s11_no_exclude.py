import numpy as np
import torch
from lab.runcache import cache_dir

svd = torch.load(cache_dir() / "lm02-svd.pt", weights_only=False)
sgns = torch.load(cache_dir() / "lm02-sgns.pt", weights_only=False)
vocab = svd["vocab"]
index = {w: i for i, w in enumerate(vocab)}


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


SPACES = {"svd": unit(svd["U"] * svd["S"]), "sgns": unit(sgns["word"].numpy().astype(np.float64))}


def neighbours(X, word, k=5):
    scores = X @ X[index[word]]
    scores[index[word]] = -1
    return [vocab[i] for i in np.argsort(-scores)[:k]]


RELATIONS = {
    "plural": "atom atoms cell cells protein proteins gene genes planet planets star stars river rivers "
    "mineral minerals electron electrons molecule molecules enzyme enzymes rock rocks",
    "past tense": "heat heated cool cooled form formed move moved measure measured produce produced "
    "change changed melt melted add added use used observe observed call called",
    "adjective": "acid acidic magnet magnetic atom atomic biology biological geology geological "
    "volcano volcanic metal metallic ocean oceanic electron electronic chemistry chemical "
    "history historical mathematics mathematical",
    "symbol": "sodium na iron fe copper cu gold au silver ag chlorine cl calcium ca magnesium mg "
    "zinc zn potassium k helium he lithium li",
    "unit": "energy joule force newton pressure pascal power watt voltage volt charge coulomb "
    "temperature kelvin frequency hertz resistance ohm capacitance farad mass kilogram current ampere",
}


def questions(pairs):
    """(a, a*, b, b*) for every ordered choice of two different pairs."""
    words = pairs.split()
    pairs = [(words[i], words[i + 1]) for i in range(0, len(words), 2)]
    pairs = [(a, b) for a, b in pairs if a in index and b in index]
    return [(a, a2, b, b2) for a, a2 in pairs for b, b2 in pairs if a != b]


def offset(X, a, a2, b):
    """Scores of 3CosAdd for every word, with nothing excluded."""
    return X @ (X[index[a2]] - X[index[a]] + X[index[b]])


def top(scores, excluded=()):
    for w in excluded:
        scores[index[w]] = -np.inf
    return vocab[int(np.argmax(scores))]


for name, X in SPACES.items():
    print(name, "atoms - atom + cell:", [vocab[i] for i in np.argsort(-offset(X, "atom", "atoms", "cell"))[:5]])

print("relation    questions  svd   sgns")
overall = {name: {"b": 0, "a*": 0, "a": 0, "right": 0, "other": 0, "n": 0} for name in SPACES}
for relation, pairs in RELATIONS.items():
    qs = questions(pairs)
    scores = {
        name: np.mean([top(offset(X, a, a2, b), (a, a2, b)) == b2 for a, a2, b, b2 in qs]) for name, X in SPACES.items()
    }
    print(f"{relation:11} {len(qs):9d} {scores['svd']:.3f} {scores['sgns']:.3f}")

print("nothing excluded:")
for pairs in RELATIONS.values():
    for name, X in SPACES.items():
        tally = overall[name]
        for a, a2, b, b2 in questions(pairs):
            answer = top(offset(X, a, a2, b))
            key = {b: "b", a2: "a*", a: "a", b2: "right"}.get(answer, "other")
            tally[key] += 1
            tally["n"] += 1
for name, tally in overall.items():
    print(name, {k: round(v / tally["n"], 3) for k, v in tally.items() if k != "n"})
