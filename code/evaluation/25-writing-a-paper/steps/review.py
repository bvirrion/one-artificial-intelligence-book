"""A model of conference reviewing, simulated: each paper has a true quality, each reviewer
scores it with noise of their own, and a committee accepts the papers whose mean score is
among the best. Two committees that review the same papers show how much of acceptance the
noise decides."""
import numpy as np


def scores(quality, subjective: float, reviewers: int, rng) -> np.ndarray:
    """Each paper's mean score over its reviewers: quality plus each reviewer's own noise,
    scaled so that `subjective` is the noise's share of one score's variance."""
    sd = (subjective / (1 - subjective)) ** 0.5
    noise = rng.normal(0, sd, (len(quality), reviewers))
    return quality + noise.mean(axis=1)


def accept(score, rate: float) -> np.ndarray:
    """The committee accepts the top `rate` of papers by score."""
    return score >= np.quantile(score, 1 - rate)


def two_committees(subjective: float, reviewers: int = 3, rate: float = 0.227,
                   papers: int = 200_000, seed: int = 0) -> dict:
    """The same papers reviewed by two committees with independent reviewers."""
    rng = np.random.default_rng(seed)
    quality = rng.normal(0, 1, papers)
    a, b = (accept(scores(quality, subjective, reviewers, rng), rate) for _ in range(2))
    best = accept(quality, rate)
    return {"disagree": np.mean(a != b), "rejected by the other": np.mean(~b[a]),
            "accepted in the true top": np.mean(best[a])}


def fit(rate: float, target: float, reviewers: int = 3) -> float:
    """The subjective share at which two simulated committees match `target`, the share of
    one committee's accepted papers that the other rejects (it rises with the share)."""
    low, high = 0.01, 0.99
    for _ in range(20):
        mid = (low + high) / 2
        other = two_committees(mid, reviewers, rate)["rejected by the other"]
        low, high = (mid, high) if other < target else (low, mid)
    return (low + high) / 2
