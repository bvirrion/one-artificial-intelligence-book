"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
import importlib.util
import math
from pathlib import Path

import pytest
import torch
from lab.checks import assert_causal
from lab.data import load_sample
from lab.trainer import bigram_val_loss, evaluate, split, train

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step: str):
    src = (STEPS / step).read_text(encoding="utf8").split("\ntok, tokens")[0].split("\ntorch.manual_seed")[0]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)
    return module


@pytest.fixture(scope="module")
def corpus():
    return load_sample()


def small_model(step, vocab, seed=1):
    torch.manual_seed(seed)
    return load(step).TinyGPT(vocab, d=64, block_size=32)


def test_masked_model_is_causal_at_full_block(corpus):
    tok, _ = corpus
    assert_causal(small_model("s10_train.py", tok.vocab_size), tok.vocab_size, length=32)


def test_unmasked_model_fails_the_causality_test(corpus):
    tok, _ = corpus
    with pytest.raises(AssertionError):
        assert_causal(small_model("s11_no_mask.py", tok.vocab_size), tok.vocab_size)


def test_untrained_loss_is_about_ln_vocabulary(corpus):
    tok, tokens = corpus
    model = small_model("s10_train.py", tok.vocab_size)
    every, _ = evaluate(model, split(tokens)[1], 32)
    assert abs(every - math.log(tok.vocab_size)) < 0.3


def test_unmasked_loss_is_far_below_masked_and_only_the_last_position_is_bad(corpus):
    tok, tokens = corpus
    masked = small_model("s10_train.py", tok.vocab_size)
    unmasked = small_model("s11_no_mask.py", tok.vocab_size)
    train(masked, tokens, steps=300, quiet=True)
    train(unmasked, tokens, steps=300, quiet=True)
    val = split(tokens)[1]
    every_m, last_m = evaluate(masked, val, 32)
    every_u, last_u = evaluate(unmasked, val, 32)
    assert every_u < 0.25 * every_m
    assert last_u > every_m
    assert abs(last_m - every_m) < 0.5
    assert last_u / 32 > 0.8 * every_u  # nearly all of the loss is the last position


def test_all_masked_gives_nan(corpus):
    tok, tokens = corpus
    model = small_model("s15_all_masked.py", tok.vocab_size)
    history = train(model, tokens, steps=2, record_every=1, log_every=0)
    assert math.isnan(history.train[0])


def test_short_mask_crashes():
    attention = load("s08_short_mask.py").CausalSelfAttention(d=8, block_size=4)
    with pytest.raises(RuntimeError, match="must match"):
        attention(torch.randn(2, 6, 8))


def test_bigram_baseline_is_between_uniform_and_leak(corpus):
    tok, tokens = corpus
    assert 3.0 < bigram_val_loss(tokens, tok.vocab_size) < 4.5


def test_score_std_follows_root_d():
    torch.manual_seed(0)
    for d in (16, 256):
        q, k = torch.randn(4000, d), torch.randn(4000, d)
        assert abs((q * k).sum(dim=1).std().item() / d**0.5 - 1) < 0.1
