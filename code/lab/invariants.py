"""Tests a model or a training loop must pass before a long run (Book 5 ch. 10 and 13). Each takes seconds at most."""
import copy
import math

import torch
import torch.nn.functional as F

from lab.accounting import parameters
from lab.gpt import GPT, GPTConfig


def cross_entropy(logits, y):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


@torch.no_grad()
def assert_first_loss(model, vocab_size, length=16, margin=0.25, seed=0):
    """An untrained model knows nothing: its loss on random tokens is about ln(n_v). Too far above is a bad init."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(vocab_size, (8, length), generator=g)
    y = torch.randint(vocab_size, (8, length), generator=g)
    loss, expected = cross_entropy(model(x), y).item(), math.log(vocab_size)
    assert abs(loss - expected) < margin, f"first loss {loss:.3f}, expected ln({vocab_size}) = {expected:.3f}"


def assert_shifted(train_fn, vocab_size=16, block_size=16, seed=0):
    """Random tokens have no next token to learn. train_fn(model, tokens) must not teach a small model to copy them."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = GPT(GPTConfig(vocab_size, 32, 2, 1, block_size))
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(vocab_size, (4000,), generator=g)
    train_fn(model, tokens)
    x = tokens[: 64 * block_size].reshape(64, block_size)
    with torch.no_grad():
        copy_loss = cross_entropy(model(x), x).item()
    assert copy_loss > 0.5 * math.log(vocab_size), f"the model copies its input: loss {copy_loss:.3f} on x -> x"


def assert_overfits_batch(model, x, y, steps=300, lr=3e-3, below=0.5):
    """A model that cannot memorise one batch cannot learn. Trains a copy, so the model passed in does not change."""
    trial = copy.deepcopy(model)
    opt = torch.optim.AdamW(trial.parameters(), lr=lr)
    for _ in range(steps):
        loss = cross_entropy(trial(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < below, f"loss {loss.item():.3f} on one batch after {steps} steps"


@torch.no_grad()
def assert_block_limit(model, block_size=None):
    """A sequence at the block size runs, with an output per position. One token more raises instead of passing."""
    T = block_size or model.cfg.block_size
    ids = torch.zeros((1, T), dtype=torch.long)
    assert model(ids).shape[1] == T, "fewer outputs than positions at the block size"
    try:
        model(torch.zeros((1, T + 1), dtype=torch.long))
    except (IndexError, RuntimeError):
        return
    raise AssertionError(f"a sequence of {T + 1} tokens ran on a block size of {T}")


def assert_parameter_count(model):
    """The formula of lab.accounting and the real tensors agree."""
    real = sum(p.numel() for p in model.parameters())
    formula = parameters(model.cfg)["total"]
    assert real == formula, f"{real} parameters, and the formula says {formula}"


def assert_deterministic(run):
    """Two calls of run(), which returns a fingerprint, give the same answer."""
    first, second = run(), run()
    assert first == second, f"same inputs, two results: {first} and {second}"
