"""lab.quant: the round trip stays within half a step, zero is exact, and sizes are what the chapter counts."""
import pytest
import torch
from lab.base_model import BASE
from lab.gpt import GPT, GPTConfig
from lab.quant import dequantise, fake_quantise, matrices, quantise_tensor, quantised_copy, size_bytes


@pytest.mark.parametrize("scheme", ["symmetric", "asymmetric"])
@pytest.mark.parametrize("bits", [8, 4, 2])
def test_round_trip_is_within_half_a_step(scheme, bits):
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0)) + (0.7 if scheme == "asymmetric" else 0)
    q, scale, zero = quantise_tensor(x, bits, scheme)
    assert (dequantise(q, scale, zero) - x).abs().max() <= scale / 2 + 1e-6
    lo, hi = (-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) if scheme == "symmetric" else (0, 2**bits - 1)
    assert q.min() >= lo and q.max() <= hi and q.dtype == torch.int32


@pytest.mark.parametrize("scheme", ["symmetric", "asymmetric"])
def test_zero_is_exact(scheme):
    x = torch.tensor([-0.31, 0.0, 0.2, 1.7])
    assert fake_quantise(x, 4, scheme)[1].item() == 0.0


def test_per_row_scales_have_one_entry_per_row():
    w = torch.randn(5, 7)
    q, scale, zero = quantise_tensor(w, 4, axis=0)
    assert scale.shape == (5, 1) and q.shape == w.shape
    assert torch.allclose(fake_quantise(w, 4, axis=0).abs().amax(dim=1), w.abs().amax(dim=1))


def test_quantised_copy_rounds_matrices_only_and_leaves_the_original():
    torch.manual_seed(0)
    model = GPT(GPTConfig(528, 16, 2, 1, 16))
    before = {n: p.clone() for n, p in model.named_parameters()}
    small = quantised_copy(model, 3, axis=0)
    for (name, p), (_, q) in zip(model.named_parameters(), small.named_parameters(), strict=True):
        assert torch.equal(p, before[name])
        assert torch.equal(p, q) == (p.dim() < 2)
    only_head = quantised_copy(model, 3, layers=["head."])
    assert [n for n, _ in matrices(model, ["head."])] == ["head.weight"]
    assert torch.equal(only_head.token.weight, model.token.weight)
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), quantised_copy(model, 32).parameters(), strict=True))


def test_sizes_of_the_base_model():
    model = GPT(BASE)
    assert size_bytes(model, 32) == 4 * 942_848
    assert size_bytes(model, 8) == 957_548 and size_bytes(model, 4, axis=0) == 511_616
