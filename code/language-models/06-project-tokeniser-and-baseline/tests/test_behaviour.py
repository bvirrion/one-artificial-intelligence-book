"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import hashlib

import numpy as np
import pytest
import torch
from lab.baseline import _backoff, _counts, _mixture, backoff_val_loss, fit_weights, ngram_val_loss, score_ladder
from lab.data import DATA
from lab.tokenizer import Tokenizer
from lab.trainer import bigram_val_loss, split

PROBE = "The temperature of the water, in 2 forms.\n\nA cell's energy."
STORED = [330, 256, 364, 449, 267, 349, 274, 259, 444, 44, 286, 32, 50, 362, 109, 115, 46, 308, 65, 428, 39, 115, 424,
          265, 103, 121, 46]


@pytest.fixture(scope="module")
def tokens():
    """A text-like sequence: a random walk over 40 tokens with sticky transitions, 20 000 long."""
    rng = np.random.default_rng(0)
    table = rng.dirichlet(np.full(40, 0.2), size=40)
    out = [0]
    for _ in range(19_999):
        out.append(int(rng.choice(40, p=table[out[-1]])))
    return np.array(out)


def test_frozen_merges_and_stored_encoding():
    assert hashlib.sha256((DATA / "merges_512.json").read_bytes()).hexdigest()[:12] == "967b1741180d"
    tok = Tokenizer.load(DATA / "merges_512.json")
    assert tok.encode(PROBE) == STORED and tok.decode(STORED) == PROBE


def test_leftmost_merging_is_caught_by_the_stored_encoding_only():
    tok = Tokenizer.load(DATA / "merges_512.json")
    ids = list(PROBE.encode())
    while (pair := next((p for p in zip(ids, ids[1:], strict=False) if p in tok.merges), None)) is not None:
        merged, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                merged.append(tok.merges[pair])
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        ids = merged
    assert tok.decode(ids) == PROBE and ids != STORED


def test_bigram_agrees_with_the_frozen_trainer(tokens):
    lab = bigram_val_loss(torch.tensor(tokens), 40)
    assert abs(ngram_val_loss(tokens, 2, 40) - lab) < 1e-5
    assert abs(ngram_val_loss(tokens, 2, 40, k=1.0) - lab) > 1e-3


def test_counting_validation_is_a_leak(tokens):
    train, val = split(tokens)
    honest = ngram_val_loss(tokens, 3, 40)
    leaked = ngram_val_loss(tokens, 3, 40, val=val)
    assert honest == ngram_val_loss(train, 3, 40, val=val) and leaked < honest


def test_ladder_from_one_array_equals_ladder_from_two(tokens):
    train, val = split(tokens)
    assert score_ladder(tokens, 40) == score_ladder(train, 40, val=val)


def test_backoff_is_a_distribution_for_seen_and_unseen_contexts(tokens):
    for context in ([int(tokens[5]), int(tokens[6])], [39, 39]):
        p = []
        for t in range(40):
            score = np.array(context + [t])
            p.append(_backoff([_counts(tokens, score, m, 40) for m in range(1, 4)], 7.0, 40)[0])
        assert abs(sum(p) - 1) < 1e-9


def test_backoff_of_an_unseen_context_is_the_order_below(tokens):
    train, score = tokens[tokens != 39], np.array([39, 39, 0])
    tables = [_counts(train, score, m, 40) for m in range(1, 4)]
    assert tables[2][1][0] == 0 and tables[1][1][-1] == 0
    assert np.isclose(_backoff(tables, 5.0, 40)[0], _backoff(tables[:1], 5.0, 40)[-1])
    assert not np.isclose(_backoff(tables, 5.0, 40)[0], 1 / 40)


def test_em_never_lowers_the_fit_likelihood(tokens):
    train, val = split(tokens)
    p = _mixture(train, val, 4, 40, 0.1)
    w, last = np.full(4, 0.25), -np.inf
    for _ in range(20):
        now = np.log(p @ w).mean()
        assert now >= last - 1e-12
        last = now
        w = (p * w / (p * w).sum(axis=1, keepdims=True)).mean(axis=0)
    assert abs(w.sum() - 1) < 1e-12 and abs(sum(fit_weights(train, 4, 40)) - 1) < 1e-9


def test_backoff_beats_the_bigram_on_text_with_memory():
    rng = np.random.default_rng(1)
    words = [rng.integers(40, size=rng.integers(2, 6)).tolist() for _ in range(30)]
    tokens = np.concatenate([words[i] for i in rng.integers(30, size=6000)])
    assert backoff_val_loss(tokens, 4, 40, 10.0) < ngram_val_loss(tokens, 2, 40) - 0.2
