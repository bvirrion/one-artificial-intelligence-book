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
    print(f"{'model':18} {'test ll':>8} {'modes':>6} {'quality':>8} {'copies':>7}")
    for name, r in table(train, test).items():
        print(
            f"{name:18} {r['test_ll']:8.3f} {r['modes']:6d} "
            f"{r['quality']:8.3f} {r['copies']:7.3f}"
        )
