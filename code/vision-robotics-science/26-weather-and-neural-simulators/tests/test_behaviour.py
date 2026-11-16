"""The chapter's machinery without a trained model: the Lorenz-96 tendency and integrators,
the stepper's shape and locality, the forecast helper, Burgers' solver and the spectral
layer's independence from the grid."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import burgers  # noqa: E402
import fno  # noqa: E402
import l96  # noqa: E402
import stepper  # noqa: E402


def test_tendency_matches_the_equation_by_hand():
    x = np.arange(1.0, 41.0)
    i = 5
    by_hand = (x[i + 1] - x[i - 2]) * x[i - 1] - x[i] + 8.0
    assert l96.tendency(x)[i] == by_hand
    assert l96.tendency(x)[0] == (x[1] - x[38]) * x[39] - x[0] + 8.0


def test_rest_state_is_a_fixed_point_and_rk4_is_fourth_order():
    rest = np.full(40, 8.0)
    assert np.allclose(l96.run(rest, 5), rest)
    x = l96.attractor(3)[0]
    ref = l96.run(x, 1, inner=200)[-1]
    e1 = np.abs(l96.run(x, 1, inner=5)[-1] - ref).max()
    e2 = np.abs(l96.run(x, 1, inner=10)[-1] - ref).max()
    assert 12 < e1 / e2 < 20                       # halving the step divides the error by 16


def test_coarse_model_is_euler_with_a_wrong_forcing():
    x = l96.attractor(4)[0]
    y = x
    for _ in range(3):
        y = y + l96.DT / 3 * l96.tendency(y, 7.0)
    assert np.allclose(l96.coarse(x), y)


def test_attractor_states_are_on_the_attractor():
    x = l96.attractor(0, 20)
    assert x.shape == (20, 40) and 1.5 < x.mean() < 3.2 and 3.0 < x.std() < 4.3


def test_stepper_is_local_and_shared():
    torch.manual_seed(0)
    model = stepper.Stepper()
    x = torch.randn(3, 40)
    y = model(x)
    assert y.shape == (3, 40)
    z = x.clone()
    z[:, 20] += 1.0
    changed = (model(z) - y).abs().max(0).values > 0
    assert changed.nonzero().flatten().tolist() == [18, 19, 20, 21, 22]
    assert torch.allclose(model(torch.roll(x, 7, -1)), torch.roll(y, 7, -1), atol=1e-6)


def test_forecast_keeps_the_requested_leads():
    out = stepper.forecast(lambda x: x + 1, np.zeros(40), (1, 3, 4))
    assert out.shape == (3, 40) and out[:, 0].tolist() == [1.0, 3.0, 4.0]


def test_burgers_conserves_the_mean_and_damps_energy():
    u0 = burgers.initial(1, n=256)
    u = burgers.solve(u0, t=0.2)
    assert abs(u.mean() - u0.mean()) < 1e-10
    assert (u ** 2).sum() < (u0 ** 2).sum()


def test_burgers_without_nonlinearity_is_the_heat_equation():
    n = 128
    x = np.arange(n) * 2 * np.pi / n
    u = burgers.solve(1e-6 * np.sin(3 * x), t=0.5, nu=0.1)
    assert np.allclose(u, 1e-6 * np.exp(-0.1 * 9 * 0.5) * np.sin(3 * x), atol=1e-11)


def test_pairs_subsample_the_fine_solution():
    x64, y64 = burgers.pairs([7], n=64, fine=256)
    x256, y256 = burgers.pairs([7], n=256, fine=256)
    assert np.allclose(x64, x256[:, ::4]) and np.allclose(y64, y256[:, ::4])


def test_spectral_layer_works_on_any_grid():
    torch.manual_seed(0)
    layer = fno.Spectral(4, 6)
    x = torch.linspace(0, 2 * np.pi, 257)[:-1]
    h = torch.stack([torch.sin(x), torch.cos(2 * x), torch.sin(5 * x), torch.cos(x)])[None]
    fine = layer(h)
    coarse = layer(h[..., ::4])
    assert torch.allclose(fine[..., ::4], coarse, atol=1e-5)


def test_fno_shape_and_size():
    model = fno.FNO()
    assert model(torch.zeros(2, 64)).shape == (2, 64)
    assert model(torch.zeros(2, 256)).shape == (2, 256)
    assert sum(p.numel() * (1 + p.is_complex()) for p in model.parameters()) == 106_977
