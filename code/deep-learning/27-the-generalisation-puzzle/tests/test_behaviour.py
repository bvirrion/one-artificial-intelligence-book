"""The chapter's functions on small inputs: scikit-learn's digits stand in for Fashion-MNIST,
so nothing is downloaded, and the lab cache is a temporary directory."""
import math
import sys
from pathlib import Path

import lab.images
import pytest
import torch
from torch import nn


def digits_as_fashion():
    """The 1,797 digits of scikit-learn, padded from 8x8 to 28x28: 1,400 train, 397 test."""
    train_x, train_y, test_x, test_y = lab.images.load_digits()
    pad = lambda images: nn.functional.pad(images, [10] * 4)  # noqa: E731
    return pad(train_x), train_y, pad(test_x), test_y


lab.images.load_fashion = digits_as_fashion
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s01_fit  # noqa: E402
import s13_bias_variance  # noqa: E402
from s01_fit import corrupt, fit, mlp, run, shifted  # noqa: E402
from s05_vc import need, vc_bound  # noqa: E402
from s06_rademacher import signs  # noqa: E402
from s08_features import data, error, features, min_norm  # noqa: E402
from s11_gradient import descend  # noqa: E402


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))


def test_corrupt_redraws_the_given_fraction_and_is_fixed_by_its_seed():
    labels = torch.arange(10).repeat(1_000)
    assert torch.equal(corrupt(labels, 0.0), labels)
    changed = (corrupt(labels, 1.0) != labels).float().mean().item()
    assert abs(changed - 0.9) < 0.02
    assert abs((corrupt(labels, 0.5) != labels).float().mean().item() - 0.45) < 0.02
    assert torch.equal(corrupt(labels, 0.5), corrupt(labels, 0.5))
    assert not torch.equal(corrupt(labels, 0.5, seed=1), corrupt(labels, 0.5, seed=2))
    assert int(corrupt(labels, 1.0).max()) == 9 and int(corrupt(labels, 1.0).min()) == 0


def test_the_data_are_rows_of_784_pixels():
    assert s01_fit.x.shape == (1_400, 784) and s01_fit.test_x.shape == (397, 784)
    assert sum(p.numel() for p in mlp().parameters()) == 784 * 512 + 512 + 512 * 10 + 10


def test_fit_stops_at_a_perfect_fit_or_at_the_cap():
    history = fit(mlp(), s01_fit.y, cap=2)
    assert len(history) == 2 and set(history[0]) == {"loss", "train", "test"}
    history = fit(mlp(), s01_fit.y)
    assert history[-1]["train"] == 1.0 and all(h["train"] < 1.0 for h in history[:-1])
    assert len(history) < 600


def test_shifted_moves_each_image_by_at_most_the_given_pixels_and_every_offset_occurs():
    image = torch.zeros(28, 28)
    image[14, 14] = 1.0
    batch = image.flatten().repeat(500, 1)
    moved = shifted(batch, 2, torch.Generator().manual_seed(0)).view(-1, 28, 28)
    where = {tuple((m == 1).nonzero()[0].tolist()) for m in moved}
    assert where == {(r, c) for r in range(12, 17) for c in range(12, 17)}
    assert torch.equal(shifted(batch, 0, torch.Generator().manual_seed(0)), batch)


def test_run_is_kept_in_the_cache_by_its_settings(tmp_path):
    first = run(cap=1)
    assert len(list(tmp_path.glob("dl27-*.json"))) == 1
    assert run(cap=1) == first
    run(cap=1, noise=1.0)
    assert len(list(tmp_path.glob("dl27-*.json"))) == 2


def test_vc_bound_counts_every_weight_and_bias():
    assert vc_bound((512,))[0] == 785 * 512 + 513 == 402_433
    assert vc_bound((512, 512))[0] == 785 * 512 + 513 * 512 + 513
    w, d = vc_bound((16,))
    assert w == 12_577 and d > w
    assert need(d, 0.1) > need(d, 0.2) > need(d, 1.0) > 0
    eps = 0.5
    assert need(1, eps) == pytest.approx(8 / eps * (2 * math.log(32 * math.e) + math.log(40)))


def test_signs_are_fixed_zero_one_draws():
    a, b = signs(10), signs(11)
    assert set(a.tolist()) == {0, 1} and torch.equal(a, signs(10)) and not torch.equal(a, b)


def test_min_norm_is_the_pseudo_inverse_and_the_ridge_its_closed_form():
    g = torch.Generator().manual_seed(0)
    for shape in ((40, 15), (15, 40)):
        phi = torch.randn(*shape, generator=g, dtype=torch.float64)
        targets = torch.randn(shape[0], 3, generator=g, dtype=torch.float64)
        coef, s = min_norm(phi, targets)
        assert torch.allclose(coef, torch.linalg.pinv(phi) @ targets)
        assert s.shape == (min(shape),) and bool((s.diff() <= 0).all())
        ridged, _ = min_norm(phi, targets, ridge=0.5)
        exact = torch.linalg.solve(phi.T @ phi + 0.5 * torch.eye(shape[1], dtype=torch.float64),
                                   phi.T @ targets)
        assert torch.allclose(ridged, exact)


def test_features_are_nested_relus_of_fixed_directions():
    x, y, test_x, test_y = data(n=50)
    assert x.dtype == torch.float64 and x.shape == (50, 784)
    small, large = features(x, 10), features(x, 30)
    assert torch.allclose(large[:, :10], small) and bool((large >= 0).all())


def test_error_counts_the_wrong_largest_outputs():
    x, y, test_x, test_y = data(n=50)
    coef, _ = min_norm(features(x, 200), torch.eye(10, dtype=torch.float64)[y])
    assert error(coef, 200, x, y) == 0.0
    assert error(-coef, 200, x, y) > 0.5


def test_descend_is_gradient_descent_and_reaches_the_minimum_norm_fit():
    g = torch.Generator().manual_seed(1)
    phi = torch.randn(20, 8, generator=g, dtype=torch.float64)
    targets = torch.randn(20, 2, generator=g, dtype=torch.float64)
    step = 1 / torch.linalg.matrix_norm(phi, 2) ** 2
    coef = torch.zeros(8, 2, dtype=torch.float64)
    for _ in range(3):
        coef = coef - step * phi.T @ (phi @ coef - targets)
    assert torch.allclose(descend(phi, targets, 3)[0], coef)
    assert torch.allclose(descend(phi, targets, 100_000)[0], min_norm(phi, targets)[0])


def test_bias_and_variance_add_up_to_the_error_of_one_fit(monkeypatch):
    monkeypatch.setattr(s13_bias_variance, "load_fashion", digits_as_fashion)
    monkeypatch.setattr(s13_bias_variance, "KS", (10, 100))
    rows = s13_bias_variance.decompose()
    train_x, train_y, test_x, test_y = digits_as_fashion()
    x, y = train_x[:8_000].flatten(1).double(), train_y[:8_000]
    test = test_x[:2_000].flatten(1).double()
    target = torch.eye(10, dtype=torch.float64)[test_y[:2_000]]
    for row in rows:
        out = s13_bias_variance.outputs(row["k"], x, y, test)
        single = ((out - target) ** 2).sum(2).mean().item()
        assert row["bias"] + row["variance"] == pytest.approx(single)
        assert row["variance"] == pytest.approx(out.var(0).sum(1).mean().item())
