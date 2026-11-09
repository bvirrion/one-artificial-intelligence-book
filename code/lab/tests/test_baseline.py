"""lab.baseline: the frozen bigram, counts by hand, and a fit that never sees validation text."""
import math

import numpy as np
import pytest
import torch
from lab import baseline
from lab.baseline import backoff_val_loss, fit_backoff, fit_weights, ngram_val_loss, score_ladder
from lab.data import load_sample
from lab.trainer import bigram_val_loss


@pytest.fixture(scope="module")
def tokens():
    return load_sample()[1]


def test_bigram_agrees_with_the_frozen_baseline(tokens):
    assert ngram_val_loss(tokens, 2, 512) == pytest.approx(bigram_val_loss(tokens, 512), abs=1e-5)
    assert ngram_val_loss(tokens, 2, 512) == pytest.approx(3.69, abs=0.005)


def test_counts_by_hand():
    train = torch.tensor([0, 1, 0, 1, 0, 2])
    val = torch.tensor([0, 1, 2])
    # After 0: 1 twice, 2 once, of 3. After 1: 0 twice, of 2. k=1 over 3 tokens.
    expected = -(math.log((2 + 1) / (3 + 3)) + math.log((0 + 1) / (2 + 3))) / 2
    assert ngram_val_loss(train, 2, 3, k=1.0, val=val) == pytest.approx(expected)
    # Unigram: 0 three, 1 two, 2 one, of 6.
    expected = -(math.log(4 / 9) + math.log(3 / 9) + math.log(2 / 9)) / 3
    assert ngram_val_loss(train, 1, 3, k=1.0, val=val) == pytest.approx(expected)


def test_mixture_by_hand():
    train = torch.tensor([0, 1, 0, 1, 0, 2])
    val = torch.tensor([0, 1])
    unigram, bigram = (2 + 1) / (6 + 3), (2 + 1) / (3 + 3)
    expected = -math.log(0.25 * unigram + 0.75 * bigram)
    assert ngram_val_loss(train, 2, 3, weights=[0.25, 0.75], k=1.0, val=val) == pytest.approx(expected)


def test_backoff_by_hand():
    train = torch.tensor([0, 1, 0, 1, 0, 2])
    val = torch.tensor([0, 1])
    p1 = (2 + 1 * (1 / 3)) / (6 + 1)
    p2 = (2 + 1 * p1) / (3 + 1)
    assert backoff_val_loss(train, 2, 3, 1.0, val=val) == pytest.approx(-math.log(p2))


def test_an_unseen_context_falls_through_to_the_order_below():
    train = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    val = torch.tensor([2, 2, 1])  # (2, 2) is a context never seen
    assert np.isfinite(backoff_val_loss(train, 3, 3, 1.0, val=val))


def test_counting_the_validation_text_is_a_leak_and_shows(tokens):
    honest = ngram_val_loss(tokens, 2, 512)
    n = int(0.9 * len(tokens))
    leaked = ngram_val_loss(tokens, 2, 512, val=tokens[n:])
    assert leaked < honest - 0.05


def test_the_ladder_fits_on_training_tokens_only(tokens, monkeypatch):
    seen = []
    real_weights, real_backoff = baseline.fit_weights, baseline.fit_backoff
    monkeypatch.setattr(baseline, "fit_weights", lambda t, *a: seen.append(len(t)) or real_weights(t, *a))
    monkeypatch.setattr(baseline, "fit_backoff", lambda t, *a: seen.append(len(t)) or real_backoff(t, *a))
    score_ladder(tokens, 512)
    assert set(seen) == {int(0.9 * len(tokens))}
    separate = score_ladder(tokens[:1000], 512, val=tokens[1000:1100], top=3)
    assert separate["uniform"] == pytest.approx(math.log(512))


def test_fits_are_proper():
    head = load_sample()[1][:50_000]
    weights = fit_weights(head, 3, 512)
    assert sum(weights) == pytest.approx(1.0) and all(w >= 0 for w in weights)
    assert fit_backoff(head, 512, orders=(3,), strengths=(10, 30)) in {(3, 10), (3, 30)}


def test_fitted_weights_beat_equal_weights(tokens):
    head = tokens[: int(0.9 * len(tokens))]
    fitted = ngram_val_loss(tokens, 3, 512, fit_weights(head, 3, 512))
    assert fitted < ngram_val_loss(tokens, 3, 512, [1 / 3, 1 / 3, 1 / 3])


def test_ladder_goes_down(tokens):
    ladder = score_ladder(tokens, 512)
    assert ladder["uniform"] == pytest.approx(math.log(512))
    assert ladder["uniform"] > ladder["unigram"] > ladder["bigram"] > ladder["3-gram"] > ladder["backoff"]
    assert ladder["best"] == min(v for k, v in ladder.items() if k != "best")
