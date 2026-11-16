"""Masks, causality, the blind spot and the sampler, on untrained networks: no download, seconds."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_sequence import LEVELS, digits  # noqa: E402
from s02_count import bits_per_dim, fit_independent  # noqa: E402
from s03_mask import MaskedConv2d  # noqa: E402
from s04_network import PixelCNN  # noqa: E402
from s05_train import nll_bits  # noqa: E402
from s06_centre import sample  # noqa: E402
from s07_test import dependencies, raster_violations  # noqa: E402
from s08_blind_spot import unseen  # noqa: E402
from s09_gated import GatedPixelCNN  # noqa: E402


@pytest.mark.parametrize("k", [3, 5, 7])
def test_mask_a_keeps_the_half_before_the_centre_and_b_adds_the_centre(k):
    a, b = MaskedConv2d(1, 1, k, "A").mask, MaskedConv2d(1, 1, k, "B").mask
    assert a.sum() == (k * k - 1) // 2 and b.sum() == (k * k + 1) // 2
    assert torch.equal(b - a, torch.eye(k * k)[(k * k) // 2].view(k, k))


def test_masked_weights_stay_masked_after_a_step():
    conv = MaskedConv2d(1, 2, 3, "A")
    x = torch.randn(4, 1, 5, 5, generator=torch.Generator().manual_seed(0))
    conv(x).square().sum().backward()
    assert (conv.weight.grad * (1 - conv.mask)).abs().sum() == 0


def test_digits_are_integers_in_seventeen_levels():
    train, _, test, _ = digits()
    assert train.dtype == torch.long and int(train.min()) == 0 and int(train.max()) == LEVELS - 1
    assert len(train) + len(test) == 1797


def test_the_counting_model_is_normalised_and_uniform_costs_log2_17():
    train, *_ = digits()
    probs = fit_independent(train)
    assert torch.allclose(probs.sum(1), torch.ones(64))
    uniform = torch.full((64, LEVELS), 1 / LEVELS)
    assert math.isclose(bits_per_dim(uniform, train[:10]), math.log2(LEVELS), rel_tol=1e-6)


def test_the_causality_test_passes_mask_a_and_names_every_self_read_of_mask_b():
    assert raster_violations(dependencies(PixelCNN(width=8, layers=2))) == []
    bad = raster_violations(dependencies(PixelCNN(width=8, layers=2, first="B")))
    assert sorted(bad) == [(i, i) for i in range(64)]


def test_a_mask_that_keeps_the_row_below_is_caught():
    model = PixelCNN(width=8, layers=1)
    model.first.mask[2] = 1
    assert any(j > i for i, j in raster_violations(dependencies(model)))


@pytest.mark.parametrize("r,c", [(4, 4), (5, 1), (7, 7)])
def test_the_blind_spot_is_the_wedge_e_greater_than_d(r, c):
    deps = dependencies(PixelCNN(width=8, layers=13))
    wedge = {(r - d) * 8 + c + e for d in range(1, r + 1) for e in range(1, 8 - c) if e > d}
    assert set(unseen(deps, r * 8 + c)) == wedge


@pytest.mark.parametrize("classes", [0, 10])
def test_the_gated_network_is_causal_and_sees_every_earlier_pixel(classes):
    model = GatedPixelCNN(width=8, classes=classes)
    if classes:
        y = torch.tensor([3, 3, 3, 3])
        model_y = lambda x: model(x, y)  # noqa: E731
        deps = dependencies(model_y)
    else:
        deps = dependencies(model)
    assert raster_violations(deps) == []
    assert sum(len(unseen(deps, i)) for i in range(64)) == 0


def test_the_sampler_is_seeded_and_draws_valid_levels_at_any_size():
    model = GatedPixelCNN(width=8, layers=2)
    a = sample(model, 3, torch.Generator().manual_seed(1), size=5)
    b = sample(model, 3, torch.Generator().manual_seed(1), size=5)
    assert torch.equal(a, b) and a.shape == (3, 1, 5, 5)
    assert int(a.min()) >= 0 and int(a.max()) < LEVELS


def test_nll_bits_is_the_mean_cross_entropy_in_bits():
    model, x = PixelCNN(width=8, layers=1), digits()[0][:6]
    with torch.no_grad():
        logp = model(x).log_softmax(1).gather(1, x)
        assert math.isclose(nll_bits(model, x), (-logp.mean() / math.log(2)).item(), rel_tol=1e-5)
