"""Exercise 6: one-to-one accuracy of the unsupervised states, each tag matched to at most one state."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_unsupervised import TRAIN, e_step, many_to_one  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402


def main(iters=40):
    sents = TRAIN[:2900]
    vocab = {w: i for i, w in enumerate(sorted({w for s in sents for w, _ in s}))}
    xs = [np.array([vocab[w] for w, _ in s]) for s in sents]
    gold = [t for s in sents for _, t in s]
    K, rng = 12, np.random.default_rng(0)
    start, A, B = np.full(K, 1 / K), rng.dirichlet(np.ones(K), K), rng.dirichlet(np.ones(len(vocab)), K)
    for _ in range(iters):
        n_start, n_trans, n_emit, _, states = e_step(xs, start, A, B)
        start, A = n_start / n_start.sum(), n_trans / n_trans.sum(1, keepdims=True)
        B = n_emit / n_emit.sum(1, keepdims=True)
    tags = sorted(set(gold))
    joint = np.zeros((K, len(tags)))
    for s, g in zip(states, gold, strict=True):
        joint[s, tags.index(g)] += 1
    rows, cols = linear_sum_assignment(-joint)  # the matching of states to tags with the most tokens right
    return round(many_to_one(states, gold)[0], 3), round(float(joint[rows, cols].sum() / len(gold)), 3)


if __name__ == "__main__":
    print(main())
