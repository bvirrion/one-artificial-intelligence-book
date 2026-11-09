"""The chapter's functions on small inputs. Everything runs on scikit-learn's bundled digits
or on generated points, so nothing is downloaded; the lab cache is a temporary directory."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s01_path  # noqa: E402
import s08_batch  # noqa: E402
import s11_min_norm  # noqa: E402
import s12_margin  # noqa: E402
from s01_path import accuracy, f, flat, mlp, train  # noqa: E402
from s02_slice import direction, grid  # noqa: E402
from s03_spectrum import hessian  # noqa: E402
from s04_power import hvp_at, power  # noqa: E402
from s05_sign import top  # noqa: E402
from s06_edge import edge  # noqa: E402
from s09_rescale import outputs, rescale  # noqa: E402
from s10_relative import relative  # noqa: E402
from s13_connect import TS, bend, bezier  # noqa: E402


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))


def small():
    """A network of width 3, 247 parameters, so that its full Hessian is quick; with seed 3
    every unit of both hidden layers fires on some images and is silent on others."""
    model = mlp(seed=3, width=3)
    return model, flat(model)


def test_the_data_and_the_network():
    assert s01_path.x.shape == (1_400, 64) and s01_path.test_x.shape == (397, 64)
    assert s01_path.x.dtype == torch.float64
    assert len(flat(mlp())) == 64 * 32 + 32 + 32 * 32 + 32 + 32 * 10 + 10 == 3_466
    assert torch.equal(flat(mlp(seed=3)), flat(mlp(seed=3)))
    assert not torch.equal(flat(mlp(seed=3)), flat(mlp(seed=4)))


def test_f_is_half_the_squared_distance_at_the_given_parameters():
    model, theta = small()
    with torch.no_grad():
        out = model(s01_path.x)
    expected = 0.5 * ((out - torch.eye(10)[s01_path.y]) ** 2).sum(1).mean()
    assert torch.allclose(f(model, theta), expected)
    moved = theta + 0.1
    torch.nn.utils.vector_to_parameters(moved, model.parameters())
    with torch.no_grad():
        out = model(s01_path.x)
    assert torch.allclose(f(model, moved), 0.5 * ((out - torch.eye(10)[s01_path.y]) ** 2).sum(1).mean())


def test_train_is_full_batch_gradient_descent_and_calls_watch_before_each_step():
    model, theta = small()
    seen = []
    end = train(model, lr=0.1, steps=3, watch=lambda step, t: seen.append((step, t.clone())))
    assert [s for s, _ in seen] == [0, 1, 2] and torch.equal(seen[0][1], theta)
    by_hand = theta
    for _ in range(3):
        by_hand = by_hand - 0.1 * torch.autograd.functional.jacobian(lambda t: f(model, t), by_hand)
    assert torch.allclose(end, by_hand)
    assert 0.0 <= accuracy(model, end) <= 1.0


def test_direction_is_filter_normalised_and_skips_biases():
    model, theta = small()
    d, i = direction(model, theta, 5), 0
    for p in model.parameters():
        piece = d[i:i + p.numel()].view_as(p)
        if p.dim() == 2:
            assert torch.allclose(piece.norm(dim=1), theta[i:i + p.numel()].view_as(p).norm(dim=1))
        else:
            assert not piece.any()
        i += p.numel()
    assert torch.equal(d, direction(model, theta, 5)) and not torch.equal(d, direction(model, theta, 6))


def test_grid_is_the_loss_on_the_plane():
    model, theta = small()
    d1, d2 = direction(model, theta, 1), direction(model, theta, 2)
    steps, losses = grid(model, theta, d1, d2, size=3, reach=0.5)
    assert steps == [-0.5, 0.0, 0.5] and losses[1][1] == pytest.approx(f(model, theta).item())
    assert losses[0][2] == pytest.approx(f(model, theta - 0.5 * d1 + 0.5 * d2).item())


def test_hessian_and_hessian_vector_products_agree_with_autograd():
    model, theta = small()
    h = hessian(model, theta)
    exact = torch.autograd.functional.hessian(lambda t: f(model, t), theta)
    assert torch.allclose(h, exact, atol=1e-10)
    v = torch.randn(len(theta), generator=torch.Generator().manual_seed(1))
    assert torch.allclose(hvp_at(model, theta)(v), h @ v, atol=1e-10)


def test_power_and_top_find_the_largest_eigenvalue():
    m = torch.diag(torch.tensor([3.0, -7.0, 1.0, 2.0]))
    assert power(m.mv, 4)[0] == pytest.approx(-7.0)
    assert top(m.mv, 4) == pytest.approx(3.0)
    assert top(torch.diag(torch.tensor([7.0, -3.0])).mv, 2) == pytest.approx(7.0)
    model, theta = small()
    largest = torch.linalg.eigvalsh(hessian(model, theta))[-1].item()
    assert top(hvp_at(model, theta), len(theta), iters=2_000) == pytest.approx(largest, rel=1e-6)


def test_edge_records_every_loss_and_the_sharpness_every_few_steps():
    losses, tops = edge(0.2, steps=60, every=25)
    assert len(losses) == 60 and [s for s, _ in tops] == [0, 25, 50]
    model = mlp()
    assert losses[0] == pytest.approx(f(model, flat(model)).item())
    assert all(t > 0 for _, t in tops)


def test_run_trains_to_the_target_and_is_kept_in_the_cache(tmp_path):
    theta, epochs = s08_batch.run(16, 0, target=0.3)
    assert epochs >= 1 and f(mlp(), theta) <= 0.3
    assert len(list(tmp_path.glob("dl28-batch-*.pt"))) == 1
    again, same = s08_batch.run(16, 0, target=0.3)
    assert same == epochs and torch.equal(again, theta)
    s08_batch.run(16, 1, target=0.3)
    assert len(list(tmp_path.glob("dl28-batch-*.pt"))) == 2


def test_rescale_keeps_the_function_and_moves_the_hessian_by_d_h_d():
    model, theta = small()
    for alpha in (0.5, 7.0):
        moved = rescale(model, theta, alpha)
        assert torch.allclose(outputs(model, moved), outputs(model, theta), atol=1e-12)
        assert torch.allclose(rescale(model, moved, 1 / alpha), theta)
        pieces, before = torch.split(moved, sizes := [p.numel() for p in model.parameters()]), torch.split(theta, sizes)
        for piece, old, factor in zip(pieces, before, [alpha, alpha, 1 / alpha, 1, 1, 1], strict=True):
            assert torch.allclose(piece, factor * old)
    alpha = 3.0
    sizes = [p.numel() for p in model.parameters()]
    scale = torch.cat([torch.full((n,), s) for n, s in zip(sizes, [1 / alpha, 1 / alpha, alpha] + [1.0] * 3,
                                                              strict=True)])
    h, h_moved = hessian(model, theta), hessian(model, rescale(model, theta, alpha))
    assert torch.allclose(h_moved, scale[:, None] * h * scale[None, :], atol=1e-9)


def test_relative_sharpness_does_not_change_under_the_rescaling():
    model, theta = small()
    size = theta.abs()
    dense = torch.linalg.eigvalsh(size[:, None] * hessian(model, theta) * size[None, :])[-1].item()
    assert relative(model, theta) == pytest.approx(dense, rel=1e-4)
    assert relative(model, rescale(model, theta, 10.0)) == pytest.approx(relative(model, theta), rel=1e-8)


def test_descend_ends_at_the_solution_nearest_its_start():
    a, b = s11_min_norm.a, s11_min_norm.b
    pinv = torch.linalg.pinv(a)
    assert torch.allclose(s11_min_norm.descend(torch.zeros(100)), pinv @ b, atol=1e-10)
    start = torch.randn(100, generator=torch.Generator().manual_seed(9))
    assert torch.allclose(s11_min_norm.descend(start), pinv @ b + start - pinv @ (a @ start), atol=1e-10)
    one = s11_min_norm.descend(torch.zeros(100), steps=1)
    lr = 1 / torch.linalg.matrix_norm(a, 2) ** 2
    assert torch.allclose(one, lr * a.T @ b)


def test_the_points_are_separable_and_the_svm_meets_its_margin():
    signed = s12_margin.signed
    assert signed.shape == (40, 2) and (signed @ np.array([1.0, 0.5]) > 0).all()
    w = s12_margin.svm()
    margins = signed @ w
    assert margins.min() == pytest.approx(1.0, abs=1e-6) and (margins >= 1 - 1e-6).all()


def test_descend_on_the_logistic_loss_grows_the_norm():
    seen = s12_margin.descend({1, 10, 100})
    assert sorted(seen) == [1, 10, 100]
    first = s12_margin.signed.T @ np.full(40, 0.5) / 40
    assert np.allclose(seen[1], first)
    second = first + s12_margin.signed.T @ (1 / (1 + np.exp(s12_margin.signed @ first))) / 40
    assert np.allclose(s12_margin.descend({2})[2], second)
    assert np.linalg.norm(seen[1]) < np.linalg.norm(seen[10]) < np.linalg.norm(seen[100])


def test_bezier_and_bend():
    a, b, m = torch.zeros(3), torch.ones(3), torch.tensor([2.0, 0.0, 1.0])
    assert torch.equal(bezier(a, m, b, 0.0), a) and torch.equal(bezier(a, m, b, 1.0), b)
    assert torch.allclose(bezier(a, m, b, 0.5), a / 4 + m / 2 + b / 4)
    assert TS[0] == 0.0 and TS[-1] == 1.0 and len(TS) == 21
    model, theta = small()
    other = flat(mlp(seed=1, width=3))
    assert torch.allclose(bend(model, theta, other, steps=0), (theta + other) / 2)
