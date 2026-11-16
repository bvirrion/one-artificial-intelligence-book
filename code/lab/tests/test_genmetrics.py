"""lab.genmetrics against closed forms: the Frechet distance of known Gaussians, unbiased
estimators near zero on equal laws, and the sliced distance of a shift (fast)."""
import math

import lab.genmetrics as M
import pytest
import torch


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_the_frechet_distance_of_known_gaussians():
    d = 4
    eye = torch.eye(d, dtype=torch.float64)
    assert abs(M.frechet_distance(torch.zeros(d), eye, torch.zeros(d), eye)) < 1e-10
    assert math.isclose(M.frechet_distance(torch.zeros(d), eye, torch.full((d,), 0.5), eye), 1.0)
    # diagonal covariances: sum over axes of (s1 - s2)^2
    s1, s2 = torch.tensor([1.0, 2.0, 0.5, 3.0]), torch.tensor([2.0, 2.0, 1.0, 1.0])
    want = float(((s1 - s2) ** 2).sum())
    got = M.frechet_distance(torch.zeros(d), torch.diag(s1 ** 2), torch.zeros(d), torch.diag(s2 ** 2))
    assert math.isclose(got, want, rel_tol=1e-9)


def test_the_frechet_distance_of_non_commuting_covariances_is_symmetric_and_positive():
    a = torch.randn(5, 5, generator=gen(1), dtype=torch.float64)
    b = torch.randn(5, 5, generator=gen(2), dtype=torch.float64)
    c1, c2 = a @ a.T + 0.1 * torch.eye(5), b @ b.T + 0.1 * torch.eye(5)
    m = torch.zeros(5)
    f12, f21 = M.frechet_distance(m, c1, m, c2), M.frechet_distance(m, c2, m, c1)
    assert f12 > 0 and math.isclose(f12, f21, rel_tol=1e-8)
    from scipy.linalg import sqrtm
    ref = float(torch.trace(c1 + c2) - 2 * float(sqrtm((c1 @ c2).numpy()).real.trace()))
    assert math.isclose(f12, ref, rel_tol=1e-6)


def test_mutant_without_the_factor_two_is_caught():
    eye = torch.eye(3, dtype=torch.float64)

    def mutant(mu1, c1, mu2, c2):
        return float(((mu1 - mu2) ** 2).sum() + torch.trace(c1 + c2) - torch.trace(c1))
    assert M.frechet_distance(torch.zeros(3), eye, torch.zeros(3), eye) < 1e-10
    assert mutant(torch.zeros(3), eye, torch.zeros(3), eye) > 1


def test_fid_from_samples_grows_with_a_shift_and_is_small_for_equal_laws():
    x = torch.randn(4000, 8, generator=gen(1))
    y = torch.randn(4000, 8, generator=gen(2))
    assert M.fid_from_features(x, y) < 0.05
    assert abs(M.fid_from_features(x, y + 1.0) - 8.0) < 0.3


def test_kid_is_unbiased_near_zero_and_positive_for_a_shift():
    x = torch.randn(1000, 8, generator=gen(1))
    y = torch.randn(1000, 8, generator=gen(2))
    mean, std = M.kid(x, y, gen(3), subsets=10, size=400)
    assert abs(mean) < 3 * std + 1e-3
    assert M.kid(x, y + 0.5, gen(3), subsets=5, size=400)[0] > 0.05


def test_precision_and_recall_separate_quality_from_coverage():
    real = torch.randn(1000, 2, generator=gen(1))
    p, r = M.precision_recall(real, torch.randn(1000, 2, generator=gen(2)))
    assert p > 0.9 and r > 0.9
    collapsed = 0.2 * torch.randn(1000, 2, generator=gen(3))  # good samples, one region only
    p, r = M.precision_recall(real, collapsed)
    assert p > 0.95 and r < 0.4
    off = torch.randn(1000, 2, generator=gen(4)) + 6.0  # bad samples
    assert M.precision_recall(real, off)[0] < 0.05


def test_density_is_near_one_and_coverage_high_for_equal_laws():
    real = torch.randn(1000, 2, generator=gen(1))
    d, c = M.density_coverage(real, torch.randn(1000, 2, generator=gen(2)))
    assert 0.8 < d < 1.2 and c > 0.9


def test_the_sliced_distance_of_a_shift():
    x = torch.randn(4000, 4, generator=gen(1))
    shift = torch.tensor([2.0, 0.0, 0.0, 0.0])
    sw = M.sliced_wasserstein(x, x + shift, gen(2), projections=2000)
    assert abs(sw ** 2 - 4.0 / 4) < 0.08  # E[(theta . u)^2] = |u|^2 / d
    assert M.sliced_wasserstein(x, x, gen(2)) == 0.0
    assert M.sliced_wasserstein(x, x[:1000], gen(2)) < 0.1  # unequal sizes via quantiles


def test_mmd_is_near_zero_for_equal_laws():
    x, y = torch.randn(500, 2, generator=gen(1)), torch.randn(500, 2, generator=gen(2))
    assert abs(M.mmd_rbf(x, y)) < 0.01 and M.mmd_rbf(x, y + 1) > 0.1


def test_nearest_distance_finds_copies():
    train = torch.randn(100, 3, generator=gen(1))
    samples = torch.cat([train[[5, 17]], torch.randn(2, 3, generator=gen(2)) + 10])
    dist, idx = M.nearest_distance(samples, train)
    assert dist[:2].tolist() == [0.0, 0.0] and idx[:2].tolist() == [5, 17] and float(dist[2:].min()) > 5


@pytest.mark.parametrize("nll,dims,bw,want", [(100 * math.log(2), 100, None, 1.0),
                                              (0.0, 10, 0.5, 1.0), (0.0, 784, 1 / 256, 8.0)])
def test_bits_per_dim(nll, dims, bw, want):
    assert math.isclose(M.bits_per_dim(nll, dims, bw), want, rel_tol=1e-12)


def test_the_classifier_score_runs_from_one_to_the_class_count():
    assert math.isclose(M.classifier_score(torch.full((10, 4), 0.25)), 1.0, rel_tol=1e-9)
    assert math.isclose(M.classifier_score(torch.eye(4).repeat(5, 1)), 4.0, rel_tol=1e-6)
    assert math.isclose(M.classifier_score(torch.eye(4)[[0] * 20]), 1.0, rel_tol=1e-6)
