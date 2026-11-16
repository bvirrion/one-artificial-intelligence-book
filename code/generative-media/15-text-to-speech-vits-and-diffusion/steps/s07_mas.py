"""Monotonic alignment search on a toy matrix: the best monotonic path through (tokens, frames)
log-likelihoods, checked against every path by brute force, and against the Viterbi path of a
left-to-right HMM with the same emissions and equal transition probabilities."""

import itertools

import numpy as np
from lab import tts


def all_paths(n, t):
    """Every monotonic path from token 0 to token n - 1 over t frames, each token >= 1
    frame."""
    for cuts in itertools.combinations(range(1, t), n - 1):
        edges = (0, *cuts, t)
        yield np.repeat(np.arange(n), np.diff(edges))


def viterbi(logp, stay=0.5):
    """The likeliest state sequence of a left-to-right HMM (stay or move one state on)."""
    n, t = logp.shape
    q = np.full((n, t), -np.inf)
    q[0, 0] = logp[0, 0]
    back = np.zeros((n, t), dtype=int)
    for j in range(1, t):
        stay_, move = (
            q[:, j - 1] + np.log(stay),
            np.concatenate([[-np.inf], q[:-1, j - 1] + np.log(1 - stay)]),
        )
        back[:, j] = move > stay_
        q[:, j] = np.maximum(stay_, move) + logp[:, j]
    path, i = np.zeros(t, dtype=int), n - 1
    for j in range(t - 1, 0, -1):
        path[j] = i
        i -= back[i, j]
    return path


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    logp = np.log(rng.dirichlet(np.ones(4), size=10).T)  # 4 tokens, 10 frames
    path = tts.mas(logp)
    score = lambda p: logp[p, np.arange(len(p))].sum()  # noqa: E731
    best = max(all_paths(4, 10), key=score)
    print("MAS path:  ", path.tolist(), f"score {score(path):.3f}")
    print(
        "brute force",
        best.tolist(),
        f"score {score(best):.3f}, over",
        sum(1 for _ in all_paths(4, 10)),
        "paths",
    )
    print("Viterbi:   ", viterbi(logp).tolist())
    agree = 0
    for _ in range(200):
        lp = np.log(rng.dirichlet(np.ones(6), size=30).T)
        agree += np.array_equal(tts.mas(lp), viterbi(lp))
    print(f"MAS = Viterbi with equal transitions on {agree} of 200 random 6 x 30 matrices")
