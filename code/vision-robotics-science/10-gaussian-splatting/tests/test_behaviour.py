"""The chapter's tools against known answers: rotations from quaternions, covariances with the
right axes, the projection against sampled points, compositing in either direction, and the
growth and pruning that keep Adam's moments with their rows."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import splats  # noqa: E402
from lab.camera import Camera, intrinsics, look_at  # noqa: E402

CAM = Camera(intrinsics(36.0, (32, 32)), *look_at((0, -4, 0), (0, 0, 0)), (32, 32))


def test_quaternions_give_rotations_and_q_equals_minus_q():
    q = torch.randn(50, 4, generator=torch.Generator().manual_seed(0)) * 3
    R = splats.quat_to_rot(q)
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(50, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(50), atol=1e-5)
    assert torch.allclose(R, splats.quat_to_rot(-q), atol=1e-6)


def test_covariance_has_the_scales_as_its_axes():
    q = torch.tensor([[0.9, 0.1, -0.3, 0.2]])
    cov = splats.covariance(torch.tensor([[0.3, 0.1, 0.05]]), q)
    assert torch.allclose(cov, cov.transpose(1, 2), atol=1e-7)
    assert np.allclose(np.sqrt(torch.linalg.eigvalsh(cov[0]).numpy()), [0.05, 0.1, 0.3], atol=1e-5)


def test_projection_of_a_small_gaussian_matches_samples():
    cov = splats.covariance(torch.tensor([[0.05, 0.08, 0.03]]), torch.tensor([[0.8, 0.2, 0.4, 0.1]]))
    mean = torch.tensor([[0.3, 0.2, -0.1]])
    uv, cov2d, z = splats.project(mean, cov, CAM)
    exact_uv, depth, _ = CAM.project(mean.double().numpy())
    assert np.allclose(uv.double().numpy(), exact_uv, atol=1e-4) and abs(z.item() - depth[0]) < 1e-5
    pts = np.random.default_rng(0).multivariate_normal(mean[0].numpy(), cov[0].double().numpy(), 100_000)
    mc = np.cov(CAM.project(pts)[0].T)
    lin = (cov2d[0] - 0.3 * torch.eye(2)).double().numpy()
    assert np.linalg.norm(lin - mc) / np.linalg.norm(mc) < 0.02


def test_front_to_back_and_back_to_front_agree_only_when_sorted_rightly():
    gen = torch.Generator().manual_seed(1)
    n = 12
    uv = torch.rand(n, 2, generator=gen) * 24 + 4
    cov2d = torch.eye(2).expand(n, 2, 2) * 6.0
    depth, colour = torch.rand(n, generator=gen) * 4 + 1, torch.rand(n, 3, generator=gen)
    opacity = torch.full((n,), 0.7)
    image = splats.rasterise(uv, cov2d, depth, colour, opacity)
    paint = torch.as_tensor(splats.nerf.BACKGROUND).repeat(32 * 32, 1)
    v, u = torch.meshgrid(torch.arange(32) + 0.5, torch.arange(32) + 0.5, indexing="ij")
    pix = torch.stack([u.flatten(), v.flatten()], -1)
    for i in torch.argsort(depth, descending=True):              # the painter's way, far to near
        d = pix - uv[i]
        a = (opacity[i] * torch.exp(-0.5 * (d * d).sum(1) / 6.0)).clamp(max=0.99)[:, None]
        paint = a * colour[i] + (1 - a) * paint
    assert torch.allclose(image, paint.T.reshape(3, 32, 32), atol=1e-5)
    wrong = splats.rasterise(uv, cov2d, depth, colour, opacity, order="back")
    assert (wrong - image).abs().max() > 0.05


def test_densify_clones_small_splits_large_and_moves_adam_moments():
    model = splats.Splats(torch.zeros(4, 3), scale=0.02)
    with torch.no_grad():
        model.log_scale[2:] = np.log(0.1)                           # two large ones
        model.means[:, 0] = torch.arange(4.0)
    opt = splats._optimiser(model, 1e-2)
    loss = model.render(CAM).sum() + model.means.sum()
    loss.backward()
    opt.step()
    first = opt.state[model.means]["exp_avg"].clone()
    large = model.scales()[2].detach().clone()
    grad = torch.tensor([1.0, 0.0, 1.0, 0.0])                         # hot: 0 (small), 2 (large)
    cloned, split = splats.densify(model, grad, opt)
    assert (cloned, split) == (1, 1) and len(model.means) == 4 - 1 + 1 + 2
    assert torch.allclose(model.scales()[-2:], (large / 1.6).expand(2, 3), atol=1e-6)
    m = opt.state[model.means]["exp_avg"]
    assert torch.allclose(m[:3], first[[0, 1, 3]]) and (m[3:] == 0).all()
    assert opt.param_groups[0]["params"][0] is model.means


def test_prune_removes_transparent_splats():
    model = splats.Splats(torch.zeros(5, 3))
    with torch.no_grad():
        model.opacity_logit[:] = torch.tensor([-8.0, 0.0, -6.0, 1.0, -5.0])
    assert splats.prune(model) == 2 and len(model.means) == 3          # sigmoid(-5) = 0.0067 stays
