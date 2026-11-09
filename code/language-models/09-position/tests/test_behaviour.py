"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import sys
from pathlib import Path

import pytest
import torch
from lab.checks import assert_causal
from lab.gpt import GPT, GPTConfig, init_weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from positions import NoPosition, Rope, RopeAttention, Sinusoid, rotate, sinusoids  # noqa: E402

CFG = GPTConfig(vocab_size=64, d=32, heads=2, layers=1, block_size=16)


def bigger(model):
    """Weights large enough that order, if it leaks at all, moves the logits visibly."""
    model.apply(lambda m: init_weights(m, std=0.3))
    return model


def shuffle_change(model, T=16):
    x = torch.randint(64, (1, T), generator=torch.Generator().manual_seed(0))
    order = torch.randperm(T - 1, generator=torch.Generator().manual_seed(1))
    shuffled = torch.cat([x[:, order], x[:, -1:]], dim=1)
    with torch.no_grad():
        return (model(x)[0, -1] - model(shuffled)[0, -1]).abs().max().item()


def test_one_block_without_position_reads_a_bag():
    torch.manual_seed(0)
    assert shuffle_change(bigger(NoPosition(CFG))) < 1e-5


@pytest.mark.parametrize("kind", [GPT, Sinusoid, Rope])
def test_every_position_scheme_breaks_the_bag(kind):
    torch.manual_seed(0)
    model = bigger(kind(CFG))
    if kind is GPT:
        torch.nn.init.normal_(model.position.weight, std=1.0)
    assert shuffle_change(model) > 1e-2


def test_two_blocks_without_position_are_not_a_bag():
    torch.manual_seed(0)
    two = GPTConfig(vocab_size=64, d=32, heads=2, layers=2, block_size=16)
    assert shuffle_change(bigger(NoPosition(two))) > 1e-3


def test_learned_positions_crash_past_the_block():
    model = GPT(CFG)
    model(torch.zeros(1, 16, dtype=torch.long))
    with pytest.raises(IndexError):
        model(torch.zeros(1, 17, dtype=torch.long))


@pytest.mark.parametrize("kind", [Sinusoid, Rope])
def test_fixed_schemes_save_the_table_and_stay_causal(kind):
    torch.manual_seed(0)
    model = kind(CFG)
    saved = sum(p.numel() for p in GPT(CFG).parameters()) - sum(p.numel() for p in model.parameters())
    assert saved == 16 * 32
    assert_causal(model, 64)


def test_sinusoid_table():
    table = sinusoids(32, 8)
    assert torch.equal(table[0], torch.tensor([0.0, 1, 0, 1, 0, 1, 0, 1]))
    p = torch.arange(32.0)
    assert torch.allclose(table[:, 0], p.sin()) and torch.allclose(table[:, 3], (p / 10).cos(), atol=1e-6)


def test_rotation_keeps_lengths_and_depends_on_distance_only():
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8, generator=g, dtype=torch.float64), torch.randn(1, 1, 1, 8, generator=g, dtype=torch.float64)
    w = 10000 ** (-torch.arange(0, 8, 2, dtype=torch.float64) / 8)

    def score(m, n):
        return (rotate(q, m * w[None]) * rotate(k, n * w[None])).sum().item()

    assert abs(rotate(q, 7 * w[None]).norm() - q.norm()) < 1e-12
    assert abs(score(5, 2) - score(40, 37)) < 1e-12
    assert abs(score(5, 2) - score(5, 3)) > 1e-3


def rope_values_forward(attention, x):
    B, T, d = x.shape
    q, k, v = attention.split(attention.query(x)), attention.split(attention.key(x)), attention.split(attention.value(x))
    q, k, v = (rotate(t, attention.angles[:T]) for t in (q, k, v))
    scores = (q @ k.transpose(-2, -1) / attention.head_d**0.5).masked_fill(attention.future[:T, :T], float("-inf"))
    return attention.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, d))


@pytest.mark.parametrize("values_too", [False, True])
def test_rope_attention_ignores_where_the_window_starts(values_too):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, d=32, heads=2, layers=1, block_size=48)
    attention = bigger(RopeAttention(cfg))
    if values_too:
        attention.forward = rope_values_forward.__get__(attention)
    x = torch.randn(1, 16, 32)
    with torch.no_grad():
        at_start = attention(x)
        attention.angles = attention.angles[20:]
        later = attention(x)
    moved = (at_start - later).abs().max().item()
    assert (moved > 1e-3) if values_too else (moved < 1e-5)
