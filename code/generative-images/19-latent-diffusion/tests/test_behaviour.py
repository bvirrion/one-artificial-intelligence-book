"""The chapter's pieces without training: the latent network's shape, the scale check, the
equivalence of a latent scale with a schedule, and the cost counter."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))

from s04_unscaled import SHAPE, T, network, rescaled  # noqa: E402
from s06_cost import step_cost  # noqa: E402
from scale_check import LIMIT, check  # noqa: E402


def test_latent_network_keeps_the_shape():
    model = network()
    x = torch.randn(3, *SHAPE, generator=torch.Generator().manual_seed(0))
    assert model(x, torch.full((3,), 0.5)).shape == x.shape


def test_scale_check():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(500, 4, 7, 7, generator=g)
    assert check(z)[2]
    assert not check(3 * z)[2]
    uneven = z.clone()
    uneven[:, 2] *= 0.3
    overall, worst, ok = check(uneven / uneven.std())
    assert not ok and abs(overall) < 1e-3 and worst < -LIMIT


def test_scaled_latents_are_a_schedule_with_c_squared_snr():
    s, c = rescaled(T), 1.74
    ab = s.alpha_bar[1:]
    prime = c * c * ab / (c * c * ab + 1 - ab)
    assert torch.allclose(prime / (1 - prime), c * c * s.snr()[1:], rtol=1e-9)
    g = torch.Generator().manual_seed(1)
    z, eps = torch.randn(4, generator=g).double(), torch.randn(4, generator=g).double()
    a, p = ab[30], prime[30]
    k = (c * c * a + 1 - a).sqrt()
    left = (a.sqrt() * c * z + (1 - a).sqrt() * eps) / k
    assert torch.allclose(left, p.sqrt() * z + (1 - p).sqrt() * eps)


def test_step_cost_counts_more_for_pixels_than_latents():
    from s04_images import network as pixel_network
    pixel, _ = step_cost(pixel_network(), (1, 28, 28), repeats=1, batch=4)
    latent, _ = step_cost(network(), SHAPE, repeats=1, batch=4)
    assert pixel > 2 * latent > 0
