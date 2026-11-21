"""The chapter's functions on small generated data: no download, no step run."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_autoencoder import autoencoder, mse, train  # noqa: E402
from s04_pca import linear_autoencoder, pca, pca_rebuild  # noqa: E402
from s06_sweep import probe  # noqa: E402
from s09_denoise import autoencoder as autoencoder9  # noqa: E402
from s09_denoise import mask  # noqa: E402
from s09_denoise import train as train9  # noqa: E402
from s11_conv import checkerboard, conv_autoencoder  # noqa: E402


def low_rank(n=512, rank=4, seed=0):
    """Images in [0, 1] that lie near a plane of the given rank."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.rand(rank, 784, generator=g)
    weights = torch.rand(n, rank, generator=g)
    return (weights @ basis / rank).clamp(0, 1)


def test_the_autoencoder_has_the_printed_shape_and_range():
    model = autoencoder(32)
    assert sum(p.numel() for p in model.parameters()) == 419_120
    x = torch.rand(5, 784)
    assert model[0](x).shape == (5, 32)
    out = model(x)
    assert out.shape == (5, 784) and out.min() >= 0 and out.max() <= 1


def test_the_starting_weights_do_not_depend_on_what_ran_before():
    first = autoencoder(8).state_dict()
    torch.rand(1000)  # anything that moves the global generator
    second = autoencoder(8).state_dict()
    assert all(torch.equal(first[k], second[k]) for k in first)
    assert not torch.equal(autoencoder(8, seed=1)[0][0].weight, first["0.0.weight"])


def test_training_lowers_the_error_and_reads_no_label():
    x = low_rank()
    model = autoencoder(8, width=64)
    before = mse(model, x)
    train(model, x, epochs=10)
    assert mse(model, x) < 0.5 * before


def test_mse_compares_with_the_target_when_one_is_given():
    identity = torch.nn.Identity()
    x = torch.rand(10, 784)
    assert mse(identity, x) == 0.0
    assert mse(identity, x, target=x + 0.5) == pytest.approx(0.25)


def test_masking_zeroes_a_share_p_and_leaves_the_rest():
    x = torch.rand(200, 784) + 0.1  # no pixel is 0 before masking
    for p in (0.25, 0.5, 0.75):
        out = mask(x, torch.Generator().manual_seed(3), p)
        assert (out == 0).float().mean().item() == pytest.approx(p, abs=0.01)
        kept = out != 0
        assert torch.equal(out[kept], x[kept])
    assert torch.equal(mask(x, torch.Generator().manual_seed(3)), mask(x, torch.Generator().manual_seed(3)))


def test_a_denoiser_is_trained_towards_the_clean_image():
    x = torch.full((256, 784), 0.7)
    model = autoencoder9(4, width=32)
    train9(model, x, epochs=30, lr=1e-2, corrupt=lambda batch, g: torch.zeros_like(batch))
    with torch.no_grad():
        out = model(torch.zeros(1, 784))
    assert out.mean().item() == pytest.approx(0.7, abs=0.02)  # it writes the clean image, not the zeros


def test_the_pca_rebuild_error_is_the_floor_and_full_rank_is_exact():
    x = low_rank(rank=10) + 0.01 * torch.rand(512, 784, generator=torch.Generator().manual_seed(5))
    mean, s, vt = pca(x)
    for k in (1, 3, 10):
        error = ((pca_rebuild(x, mean, vt, k) - x) ** 2).mean()
        assert error.item() == pytest.approx(((s[k:] ** 2).sum() / x.numel()).item(), rel=1e-4)
    assert torch.allclose(pca_rebuild(x, mean, vt, 512), x, atol=1e-5)
    assert torch.all(s[:-1] >= s[1:])


def test_a_linear_autoencoder_cannot_go_below_the_floor_and_comes_close():
    g = torch.Generator().manual_seed(2)
    directions, _ = torch.linalg.qr(torch.randn(784, 6, generator=g))
    spreads = torch.tensor([1.0, 0.8, 0.6, 0.2, 0.1, 0.05])  # well separated after the third
    x = 0.5 + 3 * (torch.randn(2048, 6, generator=g) * spreads) @ directions.T
    _, s, _ = pca(x)
    floor = ((s[3:] ** 2).sum() / x.numel()).item()
    # Large steps on batches of 16 stop at a noisy distance from the floor: 4 % to 64 % above it over eight seeds, and
    # 69 % on a CI processor. Two quieter stages settle the weights: under 1 % above the floor on every seed tried.
    model = train(linear_autoencoder(3), x, epochs=40, lr=3e-3, batch=16)
    model = train(model, x, epochs=40, lr=3e-4, batch=64)
    model = train(model, x, epochs=20, lr=3e-5, batch=256)
    assert floor <= mse(model, x) < 1.1 * floor


def test_a_wide_linear_code_copies_the_data_directions_and_not_the_others():
    x = low_rank(rank=4)
    model = train(linear_autoencoder(784), x, epochs=30)
    _, _, vt = pca(x)
    with torch.no_grad():
        product = model[1].weight @ model[0].weight
        gap = ((product - torch.eye(784)) @ vt.T).norm(dim=0)
    assert gap[:4].mean() < 0.2 and gap[-200:].mean() > 0.6


def test_the_probe_fits_on_the_first_n_only():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 784, generator=g)
    y = (x[:, 0] > 0).long()
    test_x = torch.randn(300, 784, generator=g)
    test_y = (test_x[:, 0] > 0).long()
    assert probe(lambda v: v[:, :1], x, y, test_x, test_y, n=100) > 0.95
    shuffled = torch.cat([1 - y[:100], y[100:]])  # wrong labels on the first 100 only
    assert probe(lambda v: v[:, :1], x, shuffled, test_x, test_y, n=100) < 0.05


@pytest.mark.parametrize("kernel", [3, 4])
def test_the_conv_autoencoder_keeps_the_size(kernel):
    model = conv_autoencoder(kernel=kernel)
    x = torch.rand(3, 784)
    assert model[0](x).shape == (3, 32) and model(x).shape == (3, 784)


def test_checkerboard_is_one_without_a_pattern_and_more_with_one():
    x = torch.rand(20, 784)

    class Shift(torch.nn.Module):
        def __init__(self, extra):
            super().__init__()
            self.extra = extra

        def forward(self, v):
            return v + self.extra

    assert checkerboard(Shift(torch.full((784,), 0.1)), x) == pytest.approx(1.0, abs=1e-5)
    grid = torch.full((28, 28), 0.1)
    grid[::2, ::2] = 0.3  # three times the error at one phase of four
    assert checkerboard(Shift(grid.flatten()), x) == pytest.approx(3.0, rel=1e-5)
