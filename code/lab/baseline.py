"""Counting baselines, as built in Book 5 ch. 6: the scores every later model must beat, in nats per token.

Two ways to combine counts of several orders. A mixture adds add-k estimates with fixed weights. Back-off gives each
context its own trust: a context seen often relies on its counts, and one never seen falls through to the order below.
Weights and strengths are fitted on every tenth block of the training tokens, counted on the rest. Validation text is
never counted and never used to fit.
"""
import math

import numpy as np

from lab.trainer import split


def _counts(train, score, order, vocab_size):
    """For each position of score from order - 1 on: how often its n-gram, and its context, occur in train."""
    keys = np.zeros(len(train) - order + 1, dtype=np.int64)
    wanted = np.zeros(len(score) - order + 1, dtype=np.int64)
    for j in range(order):
        keys = keys * vocab_size + train[j : len(train) - order + 1 + j]
        wanted = wanted * vocab_size + score[j : len(score) - order + 1 + j]

    def lookup(values, query):
        table, n = np.unique(values, return_counts=True)
        at = np.searchsorted(table, query).clip(max=len(table) - 1)
        return np.where(table[at] == query, n[at], 0)

    return lookup(keys, wanted), lookup(keys // vocab_size, wanted // vocab_size)


def _mixture(train, score, n, vocab_size, k):
    """Add-k probabilities, one column per order 1..n, at the positions of score with n - 1 tokens before them."""
    columns = []
    for m in range(1, n + 1):
        gram, context = _counts(train, score, m, vocab_size)
        columns.append(((gram + k) / (context + k * vocab_size))[n - m :])
    return np.stack(columns, axis=1)


def _backoff(tables, strength, vocab_size):
    """P_m = (count(context, next) + a P_{m-1}) / (count(context) + a), from P_0 = 1 / n_v, at the highest order."""
    p = np.full(len(tables[0][0]), 1.0 / vocab_size)
    for gram, context in tables:
        p = (gram + strength * p[-len(gram) :]) / (context + strength)
    return p


def _arrays(tokens):
    return np.asarray(tokens, dtype=np.int64)


def _fitting_split(tokens):
    """(counted, scored): of 100 equal blocks, every tenth is scored, so a fit sees all of a long corpus."""
    array = _arrays(tokens)
    scored = (np.arange(len(array)) * 100 // len(array)) % 10 == 9
    return array[~scored], array[scored]


def fit_weights(tokens, n, vocab_size, k=0.1, rounds=30) -> list[float]:
    """Mixture weights for the orders 1..n, by EM on the fitting split of tokens."""
    p = _mixture(*_fitting_split(tokens), n, vocab_size, k)
    weights = np.full(n, 1.0 / n)
    for _ in range(rounds):
        weights = (p * weights / (p * weights).sum(axis=1, keepdims=True)).mean(axis=0)
    return weights.tolist()


def fit_backoff(tokens, vocab_size, orders=(3, 4, 5, 6), strengths=(1, 3, 10, 30, 100, 300)) -> tuple[int, float]:
    """The (n, strength) of lowest loss on the fitting split of tokens."""
    counted, scored = _fitting_split(tokens)
    tables = [_counts(counted, scored, m, vocab_size) for m in range(1, max(orders) + 1)]
    losses = {(n, a): -np.log(_backoff(tables[:n], a, vocab_size)).mean() for n in orders for a in strengths}
    return min(losses, key=losses.get)


def ngram_val_loss(tokens, n, vocab_size, weights=None, k=0.1, val=None) -> float:
    """Validation loss of order n. weights=None uses order n alone; else one weight per order 1..n.

    Counts tokens and scores val. Without val, tokens is cut as lab.trainer.split cuts it.
    """
    train, score = map(_arrays, (tokens, val) if val is not None else split(tokens))
    p = _mixture(train, score, n, vocab_size, k)
    return float(-np.log(p[:, -1] if weights is None else p @ np.asarray(weights)).mean())


def backoff_val_loss(tokens, n, vocab_size, strength, val=None) -> float:
    """Validation loss of back-off from order n. Counts tokens and scores val, or cuts tokens as above."""
    train, score = map(_arrays, (tokens, val) if val is not None else split(tokens))
    tables = [_counts(train, score, m, vocab_size) for m in range(1, n + 1)]
    return float(-np.log(_backoff(tables, strength, vocab_size)).mean())


def score_ladder(tokens, vocab_size, val=None, k=0.1, top=5) -> dict:
    """The rungs: uniform, unigram, bigram, mixtures of order 3..top, back-off, and the best of them."""
    train = tokens if val is not None else split(tokens)[0]
    ladder = {
        "uniform": math.log(vocab_size),
        "unigram": ngram_val_loss(tokens, 1, vocab_size, k=k, val=val),
        "bigram": ngram_val_loss(tokens, 2, vocab_size, k=k, val=val),
    }
    for n in range(3, top + 1):
        ladder[f"{n}-gram"] = ngram_val_loss(tokens, n, vocab_size, fit_weights(train, n, vocab_size, k), k, val)
    n, strength = fit_backoff(train, vocab_size)
    ladder["backoff"] = backoff_val_loss(tokens, n, vocab_size, strength, val)
    return {**ladder, "best": min(ladder.values())}
