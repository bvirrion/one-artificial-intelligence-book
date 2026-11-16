"""The chapter's functions on small generated data: no download, every step's logic checked."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s02_histogram as H  # noqa: E402
from lab.toy2d import Mixture  # noqa: E402
from s01_points import RING, points  # noqa: E402
from s03_kernels import kde_log_density  # noqa: E402
from s05_sample_kde import sample_kde  # noqa: E402
from s06_copies import copy_rate  # noqa: E402
from s07_gmm import fit_gmm, gmm_samples  # noqa: E402
from s12_map import FAMILIES  # noqa: E402


def small(n=200, seed=0):
    return RING.sample(n, torch.Generator().manual_seed(seed))


def test_the_two_sets_are_independent_draws_of_the_ring():
    train, test = points(300)
    assert train.shape == test.shape == (300, 2) and not torch.equal(train, test)
    assert torch.equal(points(300)[0], train)
    assert abs(float(train.norm(dim=1).mean()) - 2.0) < 0.05


def test_the_histogram_is_a_density_and_empty_cells_give_minus_infinity():
    train = small()
    density = H.fit(train)
    area = (2 * H.LIM / H.BINS) ** 2
    assert math.isclose(float(density.sum()) * area, 1.0, rel_tol=1e-6)
    far = torch.tensor([[0.0, 0.0]])  # the centre of the ring, where no point falls
    assert H.log_likelihood(density, far).item() == -math.inf


def test_the_kernel_estimate_is_the_mixture_of_one_bump_per_point():
    train, x = small(50), small(20, seed=3)
    for h in (0.01, 0.3):
        mix = Mixture(torch.full((50,), 1 / 50, dtype=torch.float64), train.double(),
                      torch.full((50,), h, dtype=torch.float64))
        assert torch.allclose(kde_log_density(x, train, h), mix.log_density(x.double()),
                              atol=1e-9)


def test_chunking_does_not_change_the_kernel_estimate():
    train, x = small(100), small(37, seed=4)
    assert torch.allclose(kde_log_density(x, train, 0.05, chunk=5),
                          kde_log_density(x, train, 0.05), atol=1e-12)


def test_the_kernel_estimate_integrates_to_one_in_any_dimension():
    pts = torch.randn(30, 1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    xs = torch.linspace(-8, 8, 4001, dtype=torch.float64)[:, None]
    total = float(kde_log_density(xs, pts, 0.3).exp().sum()) * float(xs[1] - xs[0])
    assert abs(total - 1) < 1e-6


def test_the_training_score_is_at_least_the_own_bump_and_grows_as_h_shrinks():
    train = small()
    scores = [kde_log_density(train, train, h).mean().item() for h in (0.1, 0.01, 0.001)]
    assert scores[0] < scores[1] < scores[2]
    assert scores[2] >= -math.log(len(train) * 2 * math.pi * 0.001 ** 2) - 1e-9


def test_sampling_is_seeded_and_a_zero_bandwidth_returns_training_points():
    train = small()
    a = sample_kde(train, 0.05, 100, torch.Generator().manual_seed(1))
    b = sample_kde(train, 0.05, 100, torch.Generator().manual_seed(1))
    assert torch.equal(a, b)
    exact = sample_kde(train, 0.0, 100, torch.Generator().manual_seed(1))
    assert all(bool((train == p).all(1).any()) for p in exact)


def test_the_copy_check_scores_its_share_on_test_points_and_one_on_copies():
    train, test = points(500)
    rate, threshold = copy_rate(test, train, test)
    assert abs(rate - 0.05) < 0.005 and threshold > 0
    assert copy_rate(train[:100], train, test)[0] == 1.0  # distance 0 to themselves


def test_the_mixture_is_seeded_and_finds_the_eight_clusters():
    train, _ = points(800)
    g1, g2 = fit_gmm(train, 8), fit_gmm(train, 8)
    assert torch.equal(gmm_samples(g1, 50), gmm_samples(g2, 50))
    radii = torch.from_numpy(g1.means_).norm(dim=1)
    assert bool(((radii - 2).abs() < 0.05).all())


def test_the_map_names_real_chapters():
    assert len(FAMILIES) == 9
    for chapters, *_ in FAMILIES.values():
        for part in chapters.replace(" ", "").split(","):
            lo, _, hi = part.partition("-")
            assert 1 <= int(lo) <= int(hi or lo) <= 26


@pytest.mark.parametrize("h", [0.003, 0.05])
def test_samples_of_a_narrow_bandwidth_score_like_data_under_the_truth(h):
    train, test = points(1000)
    s = sample_kde(train, h, 1000, torch.Generator().manual_seed(2))
    gap = float(RING.log_density(test).mean() - RING.log_density(s).mean())
    assert gap < 0.5
