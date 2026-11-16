import torch
from lab.toy2d import modes_covered
from s01_points import RING, points
from s03_kernels import kde_log_density
from s05_sample_kde import sample_kde
from s06_copies import copy_rate
from s07_gmm import fit_gmm, gmm_samples


def models(train):
    """Six models of the ring: name -> (log-density function, sampler of n points)."""
    out = {}
    for h in (0.003, 0.05, 0.5):
        out[f"kernels, h = {h}"] = (
            lambda x, h=h: kde_log_density(x, train, h),
            lambda n, h=h: sample_kde(train, h, n, torch.Generator().manual_seed(2)),
        )
    for k in (1, 4, 8):
        g = fit_gmm(train, k)
        out[f"mixture of {k}"] = (
            lambda x, g=g: torch.from_numpy(g.score_samples(x.numpy())),
            lambda n, g=g: gmm_samples(g, n),
        )
    return out


def table(train, test):
    rows = {}
    for name, (log_density, sampler) in models(train).items():
        s = sampler(2000)
        cover = modes_covered(s, RING)
        rows[name] = dict(
            test_ll=log_density(test).mean().item(),
            modes=cover["modes"],
            quality=cover["quality"],
            copies=copy_rate(s, train, test)[0],
        )
    return rows


if __name__ == "__main__":
    train, test = points()
    rows = table(train, test)
    by_ll = sorted(rows, key=lambda m: -rows[m]["test_ll"])
    by_quality = sorted(rows, key=lambda m: -rows[m]["quality"])
    print(f"{'rank':4}  {'by test log-likelihood':24}  by sample quality")
    for i, (a, b) in enumerate(zip(by_ll, by_quality, strict=True), 1):
        print(f"{i:4}  {a:24}  {b}")
    worst = by_ll[-1]
    print(
        f"{worst}: last by likelihood, rank {by_quality.index(worst) + 1} by quality, "
        f"copy rate {rows[worst]['copies']:.3f}"
    )
