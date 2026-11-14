"""What chapter 8 relies on, checked fast: the row and null split of a direction, the patch
along a direction, and the untrained model's seeding. Claims about BASE are `reference`
tests."""
import sys
from pathlib import Path

import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.interp import run_with_cache

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import subspace  # noqa: E402
from subspace import split_direction  # noqa: E402


def small():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, d=16, heads=2, layers=2, block_size=16)).eval()


def test_the_split_is_orthogonal_and_the_null_part_is_invisible():
    model = small()
    v = torch.randn(model.blocks[0].feed_forward[0].out_features)
    row, null = split_direction(model, 0, v)
    W = model.blocks[0].feed_forward[2].weight.detach()
    assert torch.allclose(row + null, v)
    assert abs((row @ null).item()) < 1e-4
    assert torch.allclose(W @ null, torch.zeros(W.shape[0]), atol=1e-5)
    assert torch.allclose(W @ row, W @ v, atol=1e-5)


def test_a_random_direction_has_a_quarter_in_the_row_space():
    model = small()
    W = model.blocks[0].feed_forward[2].weight.detach()
    g = torch.Generator().manual_seed(1)  # not 0: that stream drew the model's own weights
    shares = []
    for _ in range(200):
        v = torch.randn(W.shape[1], generator=g)
        v = v / v.norm()
        row, _ = split_direction(model, 0, v)
        shares.append((row.norm() ** 2).item())
    assert abs(sum(shares) / 200 - W.shape[0] / W.shape[1]) < 0.02


def test_a_patch_along_v_moves_only_along_v():
    model = small()
    A, B = torch.randint(0, 50, (6, 8)), torch.randint(0, 50, (6, 8))
    v = torch.randn(64)
    v = v / v.norm()
    seen = {}
    out = model.blocks[0].feed_forward[2]  # reads the patched hidden units
    h = out.register_forward_pre_hook(lambda _m, args: seen.update(t=args[0].clone()))
    try:
        subspace.patch_effect(model, "neurons.0", 7, v, (A, B, A[:, -1], B[:, -1]))
    finally:
        h.remove()
    _, ca = run_with_cache(model, A, ["neurons.0"])
    _, cb = run_with_cache(model, B, ["neurons.0"])
    ha, hb, after = ca["neurons.0"][:, 7], cb["neurons.0"][:, 7], seen["t"][:, 7]
    assert torch.allclose(after @ v, hb @ v, atol=1e-5)  # A's coordinate along v is now B's
    d = after - ha
    assert torch.allclose(d - (d @ v)[:, None] * v[None], torch.zeros_like(d), atol=1e-5)
    assert torch.equal(seen["t"][:, :7], ca["neurons.0"][:, :7])  # other positions untouched


@pytest.mark.reference
def test_the_untrained_model_is_the_same_every_time():
    from dicts import untrained_base
    a, b = untrained_base(), untrained_base()
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))
    before = torch.random.get_rng_state()
    untrained_base()
    assert torch.equal(before, torch.random.get_rng_state())
