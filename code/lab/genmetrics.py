"""Measures of a generative model's samples (Book 12, ch. 1, 8, 11 and 24).

Every function takes feature tensors (n, d): raw points for 2-D data, or the output of a
feature extractor for images (Book 12 trains its own; none of these numbers are comparable
with published FID values, which use a fixed Inception network). Computation is in float64,
results are Python floats, and every random draw comes from the torch.Generator passed in.
"""
import math

import torch


def _f64(x):
    return x.reshape(len(x), -1).double()


def gaussian_stats(feats):
    """(mean (d,), covariance (d, d)) with the n - 1 denominator."""
    x = _f64(feats)
    return x.mean(dim=0), torch.cov(x.T).reshape(x.shape[1], x.shape[1])


def _sqrt_psd(c):
    w, v = torch.linalg.eigh(c)
    return (v * w.clamp(min=0).sqrt()) @ v.T


def frechet_distance(mu1, cov1, mu2, cov2):
    """|mu1 - mu2|^2 + tr(C1 + C2 - 2 (C1 C2)^(1/2)): the squared 2-Wasserstein distance
    between two Gaussians. The trace of the square root is computed as the sum of the square
    roots of the eigenvalues of C1^(1/2) C2 C1^(1/2), which is symmetric, so no complex parts."""
    mu1, mu2, cov1, cov2 = (torch.as_tensor(v, dtype=torch.float64) for v in (mu1, mu2, cov1, cov2))
    s1 = _sqrt_psd(cov1)
    cross = torch.linalg.eigvalsh(s1 @ cov2 @ s1).clamp(min=0).sqrt().sum()
    return float(((mu1 - mu2) ** 2).sum() + torch.trace(cov1) + torch.trace(cov2) - 2 * cross)


def fid_from_features(real, fake):
    """The Frechet distance between Gaussians fitted to two feature sets. Biased upwards for
    small n: compare runs only at equal sample counts."""
    return frechet_distance(*gaussian_stats(real), *gaussian_stats(fake))


def _poly_kernel(a, b):
    return (a @ b.T / a.shape[1] + 1.0) ** 3


def _mmd2_unbiased(kxx, kyy, kxy):
    n, m = len(kxx), len(kyy)
    sxx = (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
    syy = (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
    return sxx + syy - 2 * kxy.mean()


def kid(real, fake, generator, subsets=10, size=1000):
    """Kernel inception distance: the unbiased MMD^2 with the kernel (a.b / d + 1)^3, averaged
    over `subsets` random subsets of `size` from each set (Binkowski et al. 2018).
    Returns (mean, std over subsets). Unbiased: about 0 for two samples of one distribution."""
    x, y = _f64(real), _f64(fake)
    size = min(size, len(x), len(y))
    vals = []
    for _ in range(subsets):
        a = x[torch.randperm(len(x), generator=generator)[:size]]
        b = y[torch.randperm(len(y), generator=generator)[:size]]
        vals.append(float(_mmd2_unbiased(_poly_kernel(a, a), _poly_kernel(b, b),
                                         _poly_kernel(a, b))))
    t = torch.tensor(vals, dtype=torch.float64)
    return float(t.mean()), float(t.std()) if subsets > 1 else 0.0


def _kth_radius(x, k):
    d = torch.cdist(x, x)
    return d.kthvalue(k + 1, dim=1).values  # the point itself is at distance 0


def precision_recall(real, fake, k=3):
    """(precision, recall) of the k-nearest-neighbour manifolds (Kynkaanniemi et al. 2019).

    Precision: the share of fake samples inside some real sample's k-NN ball (quality).
    Recall: the share of real samples inside some fake sample's k-NN ball (coverage).
    """
    x, y = _f64(real), _f64(fake)
    rx, ry = _kth_radius(x, k), _kth_radius(y, k)
    d = torch.cdist(y, x)  # (fake, real)
    precision = (d <= rx[None]).any(dim=1).double().mean()
    recall = (d.T <= ry[None]).any(dim=1).double().mean()
    return float(precision), float(recall)


def density_coverage(real, fake, k=5):
    """(density, coverage) (Naeem et al. 2020): density counts how many real k-NN balls hold
    each fake sample, divided by k (about 1 when the sets match, above 1 when fakes crowd
    dense regions); coverage is the share of real balls that hold at least one fake."""
    x, y = _f64(real), _f64(fake)
    rx = _kth_radius(x, k)
    inside = torch.cdist(y, x) <= rx[None]  # (fake, real)
    return float(inside.double().sum(dim=1).mean() / k), float(inside.any(dim=0).double().mean())


def sliced_wasserstein(a, b, generator, projections=256):
    """The sliced 2-Wasserstein distance: the root mean, over random unit directions, of the
    squared 1-D W2 between the projected sets (compared at matching quantiles)."""
    x, y = _f64(a), _f64(b)
    theta = torch.randn(projections, x.shape[1], generator=generator, dtype=torch.float64)
    theta = theta / theta.norm(dim=1, keepdim=True)
    px, py = (x @ theta.T).sort(dim=0).values, (y @ theta.T).sort(dim=0).values
    m = min(len(px), len(py))
    q = (torch.arange(m, dtype=torch.float64) + 0.5) / m
    px, py = (torch.quantile(p, q, dim=0) if len(p) != m else p for p in (px, py))
    return float(((px - py) ** 2).mean().sqrt())


def mmd_rbf(a, b, bandwidths=(0.1, 0.5, 1.0, 2.0)):
    """The unbiased MMD^2 with a sum of Gaussian kernels exp(-|x - y|^2 / (2 h^2))."""
    x, y = _f64(a), _f64(b)

    def k(p, q):
        d2 = torch.cdist(p, q) ** 2
        return sum(torch.exp(-d2 / (2 * h ** 2)) for h in bandwidths)
    return float(_mmd2_unbiased(k(x, x), k(y, y), k(x, y)))


def nearest_distance(samples, train):
    """(distance (n,), index (n,)) of each sample's nearest training example: a sample at
    distance about 0 is a copy (memorisation)."""
    d = torch.cdist(_f64(samples), _f64(train))
    dist, idx = d.min(dim=1)
    return dist, idx


def bits_per_dim(nll_nats, dims, bin_width=None):
    """nats per example -> bits per dimension. With bin_width (2/256 for 8-bit images scaled
    to [-1, 1], 1/256 for [0, 1]), a continuous density's nll becomes the discrete one by
    adding dims * -log(bin_width) first."""
    nll = float(nll_nats)
    if bin_width is not None:
        nll -= dims * math.log(bin_width)
    return nll / (dims * math.log(2))


def classifier_score(probs):
    """exp(E_x KL(p(y | x) || p(y))) from class probabilities (n, classes): the inception
    score's formula with our own classifier. Between 1 and the number of classes."""
    p = probs.double().clamp(min=1e-12)
    marginal = p.mean(dim=0, keepdim=True)
    return float(torch.exp((p * (p.log() - marginal.log())).sum(dim=1).mean()))
