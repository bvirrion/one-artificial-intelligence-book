"""Ranking metrics for Book 15's recommendation and search chapters (14-21).

Written in ch. 14. Every function takes rankings as a 2-D integer array, one row per
user or query, best first, and returns one value per row: the caller averages, or
bootstraps the rows for an interval.

    hits            a 0/1 matrix: is the item at each rank relevant
    recall_at_k     the share of a row's relevant items found in its top k
    precision_at_k  the share of the top k that is relevant
    reciprocal_rank 1 / the rank of the first relevant item (0 if none in the top k)
    dcg_at_k        the gains in rank order, discounted by log2(rank + 1)
    ndcg_at_k       DCG divided by the DCG of the best possible order
    coverage        the share of the catalogue that appears in some top k
    bootstrap       a percentile interval of the mean of per-row values

`truth` is either one relevant item per row, an array of shape (n,), or a list of
collections of relevant items, one per row.
"""
import numpy as np


def hits(ranked, truth, k=None) -> np.ndarray:
    """(n, k) booleans: is the item at each rank among the row's relevant items."""
    ranked = np.asarray(ranked)[:, :k]
    if isinstance(truth, np.ndarray) and truth.ndim == 1 and truth.dtype.kind in "iu":
        return ranked == truth[:, None]
    return np.array([np.isin(r, list(t)) for r, t in zip(ranked, truth, strict=True)]).reshape(ranked.shape)


def _sizes(truth, n) -> np.ndarray:
    if isinstance(truth, np.ndarray) and truth.ndim == 1 and truth.dtype.kind in "iu":
        return np.ones(n)
    return np.array([len(set(t)) for t in truth], dtype=float)


def recall_at_k(ranked, truth, k: int) -> np.ndarray:
    h = hits(ranked, truth, k)
    return h.sum(axis=1) / np.maximum(_sizes(truth, len(h)), 1)


def precision_at_k(ranked, truth, k: int) -> np.ndarray:
    return hits(ranked, truth, k).sum(axis=1) / k


def reciprocal_rank(ranked, truth, k=None) -> np.ndarray:
    h = hits(ranked, truth, k)
    first = np.argmax(h, axis=1)
    return np.where(h.any(axis=1), 1.0 / (first + 1), 0.0)


def dcg_at_k(gains, k: int) -> np.ndarray:
    """gains (n, m) in rank order: sum over the first k of gain / log2(rank + 1), rank from 1."""
    g = np.asarray(gains, dtype=float)[:, :k]
    return (g / np.log2(np.arange(2, g.shape[1] + 2))).sum(axis=1)


def ndcg_at_k(gains, k: int, ideal=None) -> np.ndarray:
    """DCG of `gains` over the DCG of `ideal` sorted best first (default: `gains` sorted),
    0 where the ideal DCG is 0."""
    best = -np.sort(-np.asarray(gains if ideal is None else ideal, dtype=float), axis=1)
    top = dcg_at_k(best, k)
    return np.divide(dcg_at_k(gains, k), top, out=np.zeros(len(top)), where=top > 0)


def coverage(ranked, n_items: int, k: int) -> float:
    return len(np.unique(np.asarray(ranked)[:, :k])) / n_items


def bootstrap(values, n: int = 1_000, seed: int = 0, level: float = 0.95) -> tuple:
    """(mean, low, high): the mean of per-row values and a percentile interval over `n`
    resamples of the rows."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    a = (1 - level) / 2
    return float(v.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))
