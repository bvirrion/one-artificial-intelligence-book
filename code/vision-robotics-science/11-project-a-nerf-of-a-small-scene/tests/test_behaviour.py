"""The project's parts against known answers, with no training: the room's box, compositing,
the occupancy grid, BARF's band weights, rotations and pose noise, the memory bound, the
surfaces each camera sees, and the acceptance test's frozen cameras."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import acceptance  # noqa: E402
import roomnerf as r  # noqa: E402


def test_rays_enter_and_leave_the_box():
    o = torch.tensor([[-5.0, 0.0, 0.5], [-5.0, 0.0, 3.0]])
    d = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    near, far, hit = r.span(o, d)
    assert hit.tolist() == [True, False]
    assert abs(near[0].item() - 3.3) < 1e-5 and abs(far[0].item() - 6.7) < 1e-5


def test_empty_field_shows_the_background_and_weights_stay_below_one():
    class Empty(torch.nn.Module):
        def forward(self, p):
            return torch.zeros(p.shape[:-1]), torch.zeros(*p.shape[:-1], 3)

    o, d, _ = r.all_rays(r.cameras(2))
    rgb, w, _ = r.march(Empty(), o, d)
    assert torch.allclose(rgb, r.BACKGROUND.expand_as(rgb))
    torch.manual_seed(0)
    _, w, _ = r.march(r.Field(), o[:300], d[:300])
    assert (w >= 0).all() and (w.sum(1) <= 1 + 1e-6).all()


def test_an_empty_grid_evaluates_nothing():
    grid = r.Grid(8)
    grid.occupied[:] = False
    o, d, _ = r.all_rays(r.cameras(1))
    calls = []

    class Spy(r.Field):
        def forward(self, p):
            calls.append(len(p))
            return super().forward(p)

    rgb, _, fraction = r.march(Spy(), o, d, grid=grid)
    assert calls == [] and fraction == 0.0
    assert torch.allclose(rgb, r.BACKGROUND.expand_as(rgb))


def test_barf_weights_open_the_bands_one_by_one():
    x = torch.rand(5, 3)
    plain = r.encode(x, 4)
    assert torch.allclose(r.encode(x, 4, torch.tensor(4.0)), plain)
    closed = r.encode(x, 4, torch.tensor(0.0))
    assert torch.allclose(closed[:, :3], x) and (closed[:, 3:] == 0).all()
    half = r.encode(x, 4, torch.tensor(1.5))                    # band 0 open, band 1 half, 2 shut
    sines = [3 + 4 * c for c in range(3)]                        # sin of band 0 for x, y, z
    for band, weight in ((0, 1.0), (1, 0.5), (2, 0.0)):
        cols = [i + band for i in sines]
        assert torch.allclose(half[:, cols], plain[:, cols] * weight, atol=1e-6)


def test_rotations_and_pose_noise():
    w = torch.tensor([[0.0, 0.0, np.pi / 2]])
    R = r.rotation(w)[0]
    assert torch.allclose(R @ torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)
    cams = r.cameras(6)
    noisy = r.perturb(cams, 1.0, seed=3)
    for a, b in zip(cams, noisy, strict=True):
        assert r.angle_between(a, b) == pytest.approx(1.0, abs=1e-3)
        assert np.allclose(-a.R.T @ a.t, -b.R.T @ b.t)            # the centre does not move


def test_the_whole_image_set_is_over_the_memory_cap():
    assert r.activation_bytes(512) < r.CAP < r.activation_bytes(40 * 64 * 64)


def test_the_ring_hardly_sees_the_table_top():
    top = r.SURFACES.index("table top")
    assert (r.surfaces(r.held_out()["above"][0]) == top).sum() > 500
    assert all((r.surfaces(c) == top).sum() < 100 for c in r.cameras(40)[::10])


def test_acceptance_cameras_are_frozen(monkeypatch):
    assert acceptance.digest(r.held_out()["above"]) == acceptance.FROZEN
    moved = r.perturb(r.held_out()["above"], 0.1)
    monkeypatch.setattr(acceptance, "held_out", lambda: {"above": moved})
    with pytest.raises(RuntimeError):
        acceptance.check(r.Field(), 0.0)
