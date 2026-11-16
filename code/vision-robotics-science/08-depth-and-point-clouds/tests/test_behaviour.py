"""The chapter's tools against known answers: block matching on a known shift, rooms that look
the same at any scale, the two losses, PointNet's invariance and the cloud distances."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import depthnet  # noqa: E402
import pointnets  # noqa: E402
import rooms  # noqa: E402
import shapes  # noqa: E402
import stereo  # noqa: E402


def test_block_matching_finds_a_known_shift():
    left = np.random.default_rng(0).random((40, 80))
    right = np.roll(left, -5, axis=1)                    # every point 5 pixels to the left
    d, cost = stereo.disparity(left, right, max_d=12)
    inner = d[5:-5, 20:-10]
    assert (np.round(inner) == 5).all() and np.abs(inner - 5).max() < 0.1     # the parabola is a model
    assert np.allclose(cost[5:-5, 20:-10], 0.0, atol=1e-9)


def test_rooms_at_twice_the_scale_look_the_same():
    a, za = rooms.rooms(2, seed=7)
    b, zb = rooms.rooms(2, seed=7, scale=2.0)
    assert np.array_equal(a, b)
    assert np.allclose(zb, 2 * za, rtol=1e-5)


def test_scale_invariant_loss_ignores_one_factor_and_l1_does_not():
    torch.manual_seed(0)
    depth = torch.rand(4, 8, 8) * 5 + 1
    log_pred = depth.log() + 0.1 * torch.randn(4, 8, 8)
    si = depthnet.si_loss(log_pred, depth)
    assert torch.isclose(depthnet.si_loss(log_pred + np.log(3.0), depth), si, atol=1e-6)
    assert depthnet.l1_loss(log_pred + np.log(3.0), depth) > 5 * depthnet.l1_loss(log_pred, depth)


def test_pointnet_is_permutation_invariant_and_the_mlp_is_not():
    torch.manual_seed(0)
    x = torch.randn(3, 128, 3)
    shuffled = x[:, torch.randperm(128)]
    for pool in ("max", "mean", "sum"):
        net = pointnets.PointNet(pool).eval()
        with torch.no_grad():
            assert torch.allclose(net(x), net(shuffled), atol=1e-5)
    mlp = pointnets.OrderedMLP().eval()
    with torch.no_grad():
        assert (mlp(x) - mlp(shuffled)).abs().max() > 1e-3


def test_clouds_are_listed_by_height_and_sphere_points_on_a_sphere():
    x, y = shapes.clouds(20, seed=3)
    assert x.shape == (20, 128, 3) and set(y) <= set(range(5))
    assert (np.diff(x[:, :, 2], axis=1) >= 0).all()
    s = x[y == 0][0]
    r = np.linalg.norm(s, axis=1)
    assert r.std() < 0.05 and 0.55 < r.mean() < 1.45


def test_shuffle_keeps_the_same_points():
    x, _ = shapes.clouds(5, seed=3)
    z = shapes.shuffled(x)
    assert not np.array_equal(x, z)
    assert all(np.array_equal(np.sort(a, 0), np.sort(b, 0)) for a, b in zip(x, z, strict=True))
