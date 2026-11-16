"""The chapter's renderer against known answers: compositing exact for constant density,
weights that never sum past 1, samples in their bins, the encoding's size, the known field,
the inverse CDF, and rays that point into the scene."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import nerf  # noqa: E402


def test_compositing_is_exact_for_constant_density():
    t = torch.linspace(1.0, 3.0, 9)[None]                          # 8 steps of 0.25 m, then the last
    sigma = torch.full((1, 9), 0.8)
    _, w = nerf.composite(sigma, torch.ones(1, 9, 3), t)
    exact = 1 - np.exp(-0.8 * 2.0)                                  # stopped within the first 2 m
    assert abs(w[0, :8].sum().item() - exact) < 1e-5


def test_weights_never_sum_past_one():
    gen = torch.Generator().manual_seed(0)
    t = nerf.samples(500, 32, "stratified", gen)
    sigma = torch.rand(500, 32, generator=gen) * 50
    _, w = nerf.composite(sigma, torch.rand(500, 32, 3, generator=gen), t)
    assert (w >= 0).all() and (w.sum(1) <= 1 + 1e-6).all()


def test_samples_stay_in_their_bins():
    gen = torch.Generator().manual_seed(1)
    t = nerf.samples(100, 16, "stratified", gen)
    edges = torch.linspace(nerf.NEAR, nerf.FAR, 17)
    assert ((t >= edges[:-1]) & (t <= edges[1:])).all()
    mid = nerf.samples(1, 16, "midpoint")
    assert torch.allclose(mid[0], (edges[:-1] + edges[1:]) / 2, atol=1e-5)


def test_encoding_size_and_values():
    x = torch.tensor([[0.5, -0.25, 1.0]])
    for L in (0, 2, 6):
        assert nerf.encode(x, L).shape == (1, 3 + 6 * L)
    e = nerf.encode(x, 2)
    assert torch.allclose(e[0, 3:5], torch.sin(torch.tensor([0.5, 1.0]) * torch.pi), atol=1e-6)


def test_known_field_inside_and_outside():
    centre, radius = nerf.SCENE.spheres[0][:2]
    points = torch.tensor([centre, [centre[0] + radius + 0.01, centre[1], centre[2]]])
    sigma, rgb = nerf.two_spheres(points)
    assert sigma.tolist() == [40.0, 0.0] and torch.allclose(rgb[0], torch.tensor(nerf.SCENE.spheres[0][2]))


def test_inverse_cdf_follows_the_weights():
    gen = torch.Generator().manual_seed(2)
    t = nerf.samples(1, 8, "midpoint")
    w = torch.tensor([[0, 0, 0.75, 0.25, 0, 0, 0, 0.0]])
    draws = nerf.inverse_cdf(t.expand(4000, 8), w.expand(4000, 8), 1, gen)[:, 0]
    edges = torch.cat([torch.tensor([nerf.NEAR]), (t[0, 1:] + t[0, :-1]) / 2, torch.tensor([nerf.FAR])])
    share = [((draws >= edges[i]) & (draws < edges[i + 1])).float().mean().item() for i in (2, 3)]
    assert abs(share[0] - 0.75) < 0.03 and abs(share[1] - 0.25) < 0.03


def test_rays_point_at_the_scene():
    o, d = nerf.all_rays(nerf.cameras()[:1])
    centre = torch.tensor([0.0, 0.0, 0.4]) - o[0]
    middle = d[16 * 32 + 16]
    assert torch.dot(middle, centre / centre.norm()) > 0.99
