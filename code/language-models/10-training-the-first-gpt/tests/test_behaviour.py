"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import pytest
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig
from lab.invariants import assert_block_limit, assert_first_loss, assert_overfits_batch, assert_shifted
from lab.trainer import split, train, windows

CFG = GPTConfig(vocab_size=64, d=32, heads=2, layers=1, block_size=16)


def unshifted(data, starts, block_size):
    x = torch.stack([data[s : s + block_size] for s in starts.tolist()])
    return x, x.clone()


def loop(model, tokens, cut=windows, steps=100, block_size=16, zero=True):
    train_data, _ = split(tokens)
    g = torch.Generator().manual_seed(1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        x, y = cut(train_data, torch.randint(len(train_data) - block_size - 1, (16,), generator=g), block_size)
        loss = F.cross_entropy(model(x).reshape(-1, model.cfg.vocab_size), y.reshape(-1))
        if zero:
            opt.zero_grad()
        loss.backward()
        opt.step()


@pytest.mark.parametrize("cut", [windows, unshifted])
def test_targets_are_the_inputs_moved_one_token_on(cut):
    data = torch.arange(100)
    x, y = cut(data, torch.tensor([3, 40]), 8)
    assert torch.equal(x[:, 1:], y[:, :-1]) == (cut is windows)
    assert torch.equal(y, x + 1) == (cut is windows)


@pytest.mark.parametrize("cut", [windows, unshifted])
def test_the_shift_test_catches_unshifted_targets(cut):
    if cut is windows:
        assert_shifted(lambda model, tokens: loop(model, tokens, cut))
    else:
        with pytest.raises(AssertionError):
            assert_shifted(lambda model, tokens: loop(model, tokens, cut))


@pytest.mark.parametrize("std", [None, 1.0])
def test_first_loss_is_ln_vocab_unless_the_init_is_broken(std):
    torch.manual_seed(0)
    model = GPT(CFG)
    if std is None:
        assert_first_loss(model, 64)
    else:
        torch.nn.init.normal_(model.head.weight, std=std)
        with pytest.raises(AssertionError):
            assert_first_loss(model, 64)


def test_cross_entropy_wants_classes_second():
    logits, y = torch.randn(2, 8, 64), torch.randint(64, (2, 8))
    with pytest.raises(RuntimeError):
        F.cross_entropy(logits, y)
    assert torch.allclose(F.cross_entropy(logits.reshape(-1, 64), y.reshape(-1)), F.cross_entropy(logits.transpose(1, 2), y))


@pytest.mark.parametrize("lr", [3e-3, 1e-6])
def test_overfitting_one_batch_needs_a_working_loop(lr):
    torch.manual_seed(0)
    x, y = torch.randint(64, (4, 16), generator=torch.Generator().manual_seed(1)), torch.randint(64, (4, 16))
    if lr > 1e-4:
        assert_overfits_batch(GPT(CFG), x, y, lr=lr)
    else:
        with pytest.raises(AssertionError):
            assert_overfits_batch(GPT(CFG), x, y, lr=lr)


def test_block_limit_raises_one_token_past():
    torch.manual_seed(0)
    assert_block_limit(GPT(CFG))


@pytest.mark.parametrize("block_size", [8, 16])
def test_the_trainer_trains_on_the_block_size_it_is_given(block_size):
    torch.manual_seed(0)
    model = GPT(CFG)
    before = model.position.weight.detach().clone()
    tokens = torch.randint(64, (3000,), generator=torch.Generator().manual_seed(2))
    train(model, tokens, steps=20, batch_size=8, block_size=block_size, log_every=0)
    moved = (model.position.weight - before).abs().amax(dim=1)
    assert moved[:8].min() > 1e-3
    assert (moved[8:].max() < 1e-4) == (block_size == 8)


def test_without_zero_grad_gradients_add_up():
    torch.manual_seed(0)
    model = GPT(CFG)
    x = torch.randint(64, (2, 16), generator=torch.Generator().manual_seed(3))
    loss = F.cross_entropy(model(x).reshape(-1, 64), x.reshape(-1))
    loss.backward(retain_graph=True)
    once = model.head.weight.grad.clone()
    loss.backward()
    assert torch.allclose(model.head.weight.grad, 2 * once)
