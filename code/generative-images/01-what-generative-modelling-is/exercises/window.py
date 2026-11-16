"""The bandwidth window in d dimensions: eight Gaussians of spread 0.1 in every coordinate,
centred on a circle of radius 2 in the first two. For each bandwidth: the copy rate (s06's
test), and the share of samples inside the 99 % ball of their nearest component."""
import math
import sys
from pathlib import Path

import torch
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.toy2d import Mixture  # noqa: E402
from s03_kernels import kde_log_density  # noqa: E402
from s05_sample_kde import sample_kde  # noqa: E402
from s06_copies import copy_rate  # noqa: E402

SIGMA = 0.1
BANDWIDTHS = [0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]


def ring(d):
    a = torch.arange(8, dtype=torch.float64) * math.pi / 4
    means = torch.zeros(8, d, dtype=torch.float64)
    means[:, 0], means[:, 1] = 2 * a.cos(), 2 * a.sin()
    return Mixture(torch.full((8,), 1 / 8, dtype=torch.float64), means,
                   torch.full((8,), SIGMA, dtype=torch.float64))


def quality(samples, mix):
    d = samples.shape[1]
    radius = SIGMA * math.sqrt(chi2.ppf(0.99, d))
    return (torch.cdist(samples.double(), mix.means).min(1).values <= radius).double().mean().item()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000  # training points
    dims = [int(v) for v in sys.argv[2:]] or [2, 4, 8, 16, 32]
    for d in dims:
        mix = ring(d)
        train = mix.sample(n, torch.Generator().manual_seed(0))
        test = mix.sample(2000, torch.Generator().manual_seed(1))
        tau = copy_rate(test, train, test)[1]
        print(f"d = {d}, n = {n}: test quality {quality(test, mix):.3f}, copy threshold {tau:.4f}")
        print("   bandwidth  copies  quality  test ll")
        for h in BANDWIDTHS:
            s = sample_kde(train, h, 2000, torch.Generator().manual_seed(2))
            ll = kde_log_density(test, train, h).mean().item()
            print(f"   {h:9.3f}  {copy_rate(s, train, test)[0]:6.3f}  {quality(s, mix):7.3f}"
                  f"  {ll:7.2f}")
