"""The chapter's functions on small inputs. scikit-learn's digits, padded to 28x28, stand in
for Fashion-MNIST, so nothing is downloaded, and the lab cache is a temporary directory."""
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

import s03_network  # noqa: E402
import s11_accept  # noqa: E402
from s01_exact import KS, ONE_HOT, curve, digits, directions, features, fit  # noqa: E402
from s02_threshold import peaks  # noqa: E402
from s03_network import CHECKS, fashion, loss_of, mlp, params, run, train  # noqa: E402
from s04_squared import mean_sd, sweep  # noqa: E402
from s11_accept import exact_passes, peak  # noqa: E402


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))


def test_digits_are_rows_of_64_and_the_first_n():
    x, y, test_x, test_y = digits(300)
    assert x.shape == (300, 64) and test_x.shape == (397, 64) and x.dtype == torch.float64
    assert torch.equal(digits(500)[0][:300], x) and torch.equal(digits(500)[1][:300], y)


def test_features_are_nested_relus_of_fixed_directions():
    x = digits(20)[0]
    assert directions().shape == (64, max(KS)) and torch.equal(directions(), directions(0))
    # Equal to rounding, not bit for bit: a matrix product of 500 columns may block its sums differently from one of 30,
    # and does on CI's processors.
    assert torch.allclose(features(x, 500)[:, :30], features(x, 30), rtol=0, atol=1e-12)
    assert torch.allclose(features(x, 3), torch.clamp(x @ directions()[:, :3] / 8, min=0))


def test_fit_is_the_pseudo_inverse_and_the_ridge_its_closed_form():
    g = torch.Generator().manual_seed(0)
    phi, y = torch.randn(12, 30, generator=g, dtype=torch.float64), torch.arange(12) % 10
    assert torch.allclose(fit(phi, y), torch.linalg.pinv(phi) @ ONE_HOT[y])
    assert torch.allclose(phi @ fit(phi, y), ONE_HOT[y])
    tall = torch.randn(40, 8, generator=g, dtype=torch.float64)
    target = ONE_HOT[torch.arange(40) % 10]
    ridge = torch.linalg.solve(tall.T @ tall + 0.5 * torch.eye(8, dtype=torch.float64), tall.T @ target)
    assert torch.allclose(fit(tall, torch.arange(40) % 10, ridge=0.5), ridge)


def test_curve_has_a_row_per_k_and_interpolates_past_n():
    rows = curve(100)
    assert [r[0] for r in rows] == list(KS)
    assert all(0.0 <= r[1] <= 1.0 and 0.0 <= r[2] <= 1.0 and r[3] > 0 for r in rows)
    assert all(r[1] == 0.0 for r in rows if r[0] >= 100)


def test_peaks_finds_the_largest_test_loss_at_n():
    k_error, error, k_loss, loss, at_n = peaks(100)
    assert k_loss == 100 and loss == max(r[3] for r in curve(100))
    assert at_n == next(r[2] for r in curve(100) if r[0] == 100)
    assert peaks(100, ridge=0.1)[2] != 100


def test_fashion_is_pooled_and_the_noise_is_nested():
    x, y, test_x, test_y = fashion(200, 0.15)
    assert x.shape == (200, 196) and test_x.shape == (397, 196)
    big = fashion(400, 0.15)
    assert torch.equal(big[1][:200], y) and torch.equal(big[0][:200], x)
    clean = fashion(400, 0.0)[1]
    changed = (big[1] != clean).float().mean().item()
    assert 0.05 < changed < 0.25 and torch.equal(fashion(400, 0.0)[3], test_y)


def test_mlp_and_params_agree():
    for width in (2, 15, 50):
        assert sum(p.numel() for p in mlp(width, 0).parameters()) == params(width)
    assert torch.equal(mlp(7, 3)[0].weight, mlp(7, 3)[0].weight)
    assert not torch.equal(mlp(7, 3)[0].weight, mlp(7, 4)[0].weight)


def test_loss_of_is_cross_entropy_or_half_the_squared_error():
    out, y = torch.tensor([[2.0, 0.0] + [0.0] * 8, [0.0] * 9 + [1.0]]), torch.tensor([0, 9])
    assert torch.isclose(loss_of(out, y, "ce"), nn.functional.cross_entropy(out, y))
    expected = 0.5 * ((1.0 + 0.0) + 0.0) / 2
    assert torch.isclose(loss_of(out, y, "mse"), torch.tensor(expected))


def test_train_scores_at_every_check_up_to_its_steps(monkeypatch):
    monkeypatch.setattr(s03_network, "CHECKS", (2, 5))
    seen = train(3, n=50, steps=5)
    assert list(seen) == [2, 5] and set(seen[5]) == {"train_error", "train_loss", "test_error", "test_loss"}
    assert seen[5]["train_loss"] < seen[2]["train_loss"] + 1.0
    assert CHECKS[-1] == 6_000


def test_run_is_kept_in_the_cache_by_its_code_and_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(s03_network, "CHECKS", (3,))
    first = run(2, n=40, steps=3)
    assert first == run(2, n=40, steps=3, seed=0, kind="ce")
    assert len(list(tmp_path.glob("dl30-mlp-*.json"))) == 1
    run(2, n=40, steps=3, kind="mse")
    assert len(list(tmp_path.glob("dl30-mlp-*.json"))) == 2 and list(first) == [3]


def test_sweep_and_mean_sd(monkeypatch):
    monkeypatch.setattr(s03_network, "CHECKS", (4,))
    table = sweep(seeds=range(2), at=4, widths=(2, 3), n=30, steps=4)
    assert list(table) == [2, 3] and len(table[2]) == 2
    assert table[3][1] == run(3, seed=1, kind="mse", n=30, steps=4)[4]
    assert table[3][1] != run(3, seed=1, kind="ce", n=30, steps=4)[4]
    rows = [{"x": 1.0}, {"x": 3.0}]
    assert mean_sd(rows, "x") == (2.0, 2**0.5)


def rows_of(*means_and_sds):
    """A sweep table from (mean, sd) pairs: two seeds per width whose mean and sd are those."""
    return {i: [{"test_error": m - s / 2**0.5}, {"test_error": m + s / 2**0.5}]
            for i, (m, s) in enumerate(means_and_sds)}


def test_peak_needs_a_rise_and_a_fall_larger_than_the_spread():
    clear = rows_of((0.5, 0.01), (0.3, 0.01), (0.4, 0.01), (0.2, 0.01))
    rise, w, before, margin = peak(clear)
    assert (w, before) == (2, 1) and abs(rise - 0.1) < 1e-9 and abs(margin - 0.01) < 1e-9
    assert peak(rows_of((0.5, 0.01), (0.3, 0.01), (0.305, 0.01), (0.2, 0.01))) is None
    assert peak(rows_of((0.5, 0.01), (0.3, 0.01), (0.4, 0.2), (0.2, 0.01))) is None
    assert peak(rows_of((0.5, 0.01), (0.3, 0.01), (0.4, 0.01), (0.395, 0.01))) is None
    assert peak(rows_of((0.5, 0.01), (0.4, 0.01), (0.3, 0.01), (0.2, 0.01))) is None


def test_the_exact_case_passes_and_a_ridge_moves_its_peak(monkeypatch):
    assert exact_passes()
    monkeypatch.setattr(s11_accept, "peaks", lambda n, ridge=0.0: (n, 0.5, n, 9.0, 0.5))
    assert not exact_passes()
    monkeypatch.setattr(s11_accept, "peaks", lambda n, ridge=0.0: (n, 0.5, 25, 9.0, 0.5))
    assert not exact_passes()
