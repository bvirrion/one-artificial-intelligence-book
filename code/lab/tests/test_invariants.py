"""lab.invariants: each test passes on the right thing and fails on a broken one."""
import pytest
import torch
import torch.nn.functional as F
from lab.base_model import TrainRecipe, train_gpt
from lab.corpus import Corpus
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from lab.invariants import (
    assert_block_limit,
    assert_deterministic,
    assert_first_loss,
    assert_overfits_batch,
    assert_parameter_count,
    assert_shifted,
)
from lab.trainer import train, windows
from torch import nn

CFG = GPTConfig(50, 32, 2, 1, 16)


def model():
    torch.manual_seed(0)
    return GPT(CFG)


def test_first_loss_passes_at_the_default_init():
    assert_first_loss(model(), 50)
    assert_first_loss(GPT(GPTConfig(528, 128, 4, 4, 128)), 528)


def test_first_loss_catches_a_large_init():
    m = model()
    nn.init.normal_(m.head.weight, std=1.0)
    with pytest.raises(AssertionError, match="first loss"):
        assert_first_loss(m, 50)


def own_loop(shift, steps=150):
    def fit(m, tokens):
        g = torch.Generator().manual_seed(1)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for _ in range(steps):
            starts = torch.randint(len(tokens) - 17, (16,), generator=g)
            x, y = windows(tokens, starts, 16)
            loss = F.cross_entropy(m(x).flatten(0, 1), (y if shift else x).flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()

    return fit


def test_shifted_passes_on_a_right_loop():
    assert_shifted(own_loop(shift=True))


def test_shifted_catches_targets_not_shifted():
    with pytest.raises(AssertionError, match="copies"):
        assert_shifted(own_loop(shift=False))


def test_shifted_passes_on_the_frozen_trainer():
    assert_shifted(lambda m, tokens: train(m, tokens, steps=150, batch_size=16, block_size=16, log_every=0))


def test_shifted_passes_on_train_gpt():
    recipe = TrainRecipe(steps=150, batch_size=16, lr=3e-3, warmup=5, eval_every=1000)
    assert_shifted(lambda m, tokens: train_gpt(m, Corpus(None, tokens, tokens), recipe))


def test_overfit_passes_and_leaves_the_model_alone():
    m = model()
    before = digest(m)
    g = torch.Generator().manual_seed(0)
    x, y = windows(torch.randint(50, (200,), generator=g), torch.arange(4) * 20, 16)
    assert_overfits_batch(m, x, y)
    assert digest(m) == before


def test_overfit_catches_a_model_that_cannot_learn():
    m = model()
    for p in m.parameters():
        p.requires_grad_(False)
    m.head.weight.requires_grad_(True)  # only the last map trains, on features that never change
    m.head.weight.data.zero_()
    x, y = windows(torch.randint(50, (200,)), torch.arange(4) * 20, 16)
    with pytest.raises(AssertionError, match="on one batch"):
        assert_overfits_batch(m, x, y, steps=10)


def test_block_limit_passes():
    assert_block_limit(model())


class Cropping(GPT):
    """Runs anything by quietly cutting the input."""

    def forward(self, ids):
        return super().forward(ids[:, -self.cfg.block_size :])


def test_block_limit_catches_silent_cropping():
    with pytest.raises(AssertionError, match="ran on a block size"):
        assert_block_limit(Cropping(CFG))


class Short(GPT):
    def forward(self, ids):
        return super().forward(ids)[:, :-1]


def test_block_limit_catches_a_lost_position():
    with pytest.raises(AssertionError, match="fewer outputs"):
        assert_block_limit(Short(CFG))


def test_parameter_count():
    m = model()
    assert_parameter_count(m)
    m.blocks[0].attention.query = nn.Linear(CFG.d, CFG.d, bias=True)
    with pytest.raises(AssertionError, match="formula"):
        assert_parameter_count(m)


def test_deterministic():
    def run():
        return digest(model())

    assert_deterministic(run)
    draws = iter(range(4))
    with pytest.raises(AssertionError, match="two results"):
        assert_deterministic(lambda: next(draws))
