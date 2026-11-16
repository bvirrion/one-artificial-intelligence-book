import torch
from lab.toy2d import modes_covered
from s03_langevin import RING, spread


def mala(log_p, score, x, step, n_steps, g):
    """Langevin proposals with a Metropolis-Hastings accept step; returns samples and the
    acceptance rate."""
    def log_q(to, frm):  # log density of proposing `to` from `frm`, up to a constant
        return -((to - frm - step * score(frm)) ** 2).sum(1) / (4 * step)

    accepted = 0.0
    for _ in range(n_steps):
        y = x + step * score(x) + (2 * step) ** 0.5 * torch.randn(x.shape, generator=g)
        log_a = log_p(y) - log_p(x) + log_q(x, y) - log_q(y, x)
        keep = torch.rand(len(x), generator=g).log() < log_a
        x = torch.where(keep[:, None], y, x)
        accepted += keep.float().mean().item() / n_steps
    return x, accepted


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    start = torch.randn(4000, 2, generator=g)
    for step in (0.005, 0.01, 0.015):
        x, rate = mala(RING.log_density, RING.score, start, step, 1000, g)
        cover = modes_covered(x, RING)
        print(f"step {step:.3f}: accepted {rate:.3f}, modes {cover['modes']},"
              f" near a cluster {cover['quality']:.3f}, spread {spread(x):.4f}")
