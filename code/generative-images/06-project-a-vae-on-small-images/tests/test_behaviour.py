"""The chapter's pieces on small inputs, without the cached models: verdicts, nearest distances, rate and
distortion, active units, principal directions, decoding, edges and fine detail."""
import math
import sys
from pathlib import Path

import torch
from lab.vae import ConvVAE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_acceptance import LIMITS, nearest, verdict  # noqa: E402
from s03_train import rate_distortion  # noqa: E402
from s04_beta_grid import active_units  # noqa: E402
from s05_latent_map import pca  # noqa: E402
from s07_holes import decode  # noqa: E402
from s11_cannot import edges, fine_share  # noqa: E402


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_verdict_applies_each_limit_in_its_direction():
    good = {"rebuild": 0.01, "confident": 0.7, "frechet": 5.0, "copy": 1.0}
    assert verdict(good)[1]
    for key, bad in (("rebuild", 0.03), ("confident", 0.5), ("frechet", 25.0), ("copy", 0.5)):
        line, passed = verdict({**good, key: bad})
        assert not passed and f"{key}" in line and "FAIL" in line
    edge = {k: v for k, (_, v) in LIMITS.items()}
    assert verdict(edge)[1]  # a value exactly at its limit passes


def test_nearest_finds_copies_and_known_distances_across_chunks():
    train = torch.rand(300, 1, 4, 4, generator=gen(0))
    x = torch.cat([train[:5], train[5:10] + 0.5])
    d = nearest(x, train, chunk=3)
    assert torch.allclose(d[:5], torch.zeros(5), atol=1e-3)
    full = torch.cdist(x.flatten(1), train.flatten(1)).min(1).values
    assert torch.allclose(d, full, atol=2e-3)


def test_rate_and_distortion_of_an_untrained_model():
    model = ConvVAE(width=4, likelihood="bernoulli").eval()
    x = torch.rand(6, 1, 28, 28, generator=gen(1))
    rate, dist = rate_distortion(model, x, batch=4)
    assert 0 <= rate < 20 and abs(dist - 784 * math.log(2)) < 120
    assert 0 <= active_units(model, x) <= 196


def test_pca_recovers_a_planted_plane():
    g = gen(2)
    plane = torch.randn(500, 2, generator=g) * torch.tensor([3.0, 2.0])
    basis = torch.linalg.qr(torch.randn(10, 2, generator=g))[0]
    points = plane @ basis.T + 0.01 * torch.randn(500, 10, generator=g)
    _, axes, share = pca(points)
    assert share > 0.999
    assert torch.allclose((axes @ basis).norm(dim=1), torch.ones(2), atol=1e-3)  # both lie in the plane


def test_decode_reshapes_flat_codes():
    model = ConvVAE(width=4, likelihood="bernoulli").eval()
    out = decode(model, torch.randn(3, 196, generator=gen(3)))
    assert out.shape == (3, 1, 28, 28) and 0 <= out.min() and out.max() <= 1


def test_edges_and_fine_detail_of_known_images():
    flat = torch.full((2, 1, 28, 28), 0.5)
    stripes = (torch.arange(28) % 2).float().expand(2, 1, 28, 28)
    assert edges(flat) == 0 and abs(edges(stripes) - 1.0) < 1e-6
    assert fine_share(stripes) > 0.99
    slow = torch.cos(2 * math.pi * torch.arange(28) / 28).expand(2, 1, 28, 28)
    assert fine_share(slow) < 1e-6
