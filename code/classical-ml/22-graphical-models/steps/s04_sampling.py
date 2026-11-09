import itertools

import numpy as np

# Each node's table: the probability that it is 1 (true), given its parents. Our numbers, made up for the example.
P_RAIN = 0.2
P_SPRINKLER = 0.3
P_WET = {(0, 0): 0.02, (0, 1): 0.9, (1, 0): 0.85, (1, 1): 0.98}  # given (rain, sprinkler)
P_NEIGHBOUR = {0: 0.05, 1: 0.8}  # the neighbour's lawn, given rain; the sprinkler does not reach it


def bern(p, value):
    return p if value else 1 - p


def joint(r, s, w, n):
    """The product of each node's probability given its parents."""
    return bern(P_RAIN, r) * bern(P_SPRINKLER, s) * bern(P_WET[r, s], w) * bern(P_NEIGHBOUR[r], n)


NAMES = ("rain", "sprinkler", "wet", "neighbour")
TABLE = {v: joint(*v) for v in itertools.product((0, 1), repeat=4)}


def prob(query, evidence):
    """P(query | evidence) by enumeration: sum the rows that agree, then divide."""
    def agree(v, fixed):
        return all(v[NAMES.index(k)] == x for k, x in fixed.items())
    top = sum(p for v, p in TABLE.items() if agree(v, {**evidence, **query}))
    return top / sum(p for v, p in TABLE.items() if agree(v, evidence))



def rejection(query, evidence, n, seed=0):
    """Sample the network parents first, keep the samples that match the evidence, count the query among them."""
    rng = np.random.default_rng(seed)
    r = rng.random(n) < P_RAIN
    s = rng.random(n) < P_SPRINKLER
    w = rng.random(n) < np.array([P_WET[a, b] for a, b in zip(r, s, strict=True)])
    nb = rng.random(n) < np.where(r, P_NEIGHBOUR[1], P_NEIGHBOUR[0])
    cols = dict(zip(NAMES, (r, s, w, nb), strict=True))
    keep = np.all([cols[k] == v for k, v in evidence.items()], axis=0)
    hit = keep & np.all([cols[k] == v for k, v in query.items()], axis=0)
    return hit.sum() / keep.sum(), int(keep.sum())


if __name__ == "__main__":
    print(f"{len(TABLE)} rows from {1 + 1 + 4 + 2} numbers; they sum to {sum(TABLE.values()):.12f}")
    print("P(rain=1, sprinkler=0, wet=1, neighbour=1) =", round(joint(1, 0, 1, 1), 6))
    print(f"P(rain) = {prob({'rain': 1}, {}):.3f}; P(rain | wet) = {prob({'rain': 1}, {'wet': 1}):.3f}")
    print(f"P(rain | wet, sprinkler) = {prob({'rain': 1}, {'wet': 1, 'sprinkler': 1}):.3f}")
    print(f"P(rain | wet, neighbour wet) = {prob({'rain': 1}, {'wet': 1, 'neighbour': 1}):.3f}")
    print(f"P(sprinkler) = {prob({'sprinkler': 1}, {}):.3f};"
          f" P(sprinkler | rain) = {prob({'sprinkler': 1}, {'rain': 1}):.3f}")
    print(f"P(sprinkler | wet) = {prob({'sprinkler': 1}, {'wet': 1}):.3f};"
          f" P(sprinkler | wet, rain) = {prob({'sprinkler': 1}, {'wet': 1, 'rain': 1}):.3f}")
    for evidence in ({"wet": 1, "sprinkler": 1}, {"wet": 0, "sprinkler": 1, "neighbour": 1}):
        estimate, kept = rejection({"rain": 1}, evidence, 100_000)
        print(f"rain given {evidence}: exact {prob({'rain': 1}, evidence):.4f}, sampled {estimate:.4f}"
              f" from {kept} of 100000 samples kept")
