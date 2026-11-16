import torch
from lab.toy2d import modes_covered
from s01_energy import energy_net, grid, log_partition
from s03_langevin import RING, langevin


def model_score(energy):
    """-grad E, the score of exp(-E) / Z, by autograd; no Z needed."""
    def score(x):
        x = x.detach().requires_grad_(True)
        return -torch.autograd.grad(energy(x).sum(), x)[0]
    return score


def contrastive(x, score, g, k=10, step=0.005):
    """CD-k: k Langevin steps begun at the data."""
    return langevin(score, x, step, k, g)


def train(sampler, steps=2000, n=256, alpha=0.01, seed=0):
    """Lower E on data, raise it on the sampler's points; alpha keeps both energies near 0."""
    energy, net = energy_net(seed)
    opt, g = torch.optim.Adam(net.parameters(), lr=1e-3), torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = RING.sample(n, g)
        fake = sampler(x, model_score(energy), g).detach()
        e_real, e_fake = energy(x), energy(fake)
        loss = e_real.mean() - e_fake.mean() + alpha * (e_real ** 2 + e_fake ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return energy


def evaluate(energy, seed=1):
    """Test log-likelihood with Z from a grid, against the truth; long Langevin from noise."""
    g = torch.Generator().manual_seed(seed)
    test = RING.sample(4000, g)
    with torch.no_grad():
        ll = (-energy(test) - log_partition(energy, 6.0, 241)).mean().item()
    x = langevin(model_score(energy), 6 * torch.rand(4000, 2, generator=g) - 3, 0.005, 1000, g)
    cover = modes_covered(x, RING)
    return ll, RING.log_density(test).mean().item(), cover["modes"], cover["quality"]


if __name__ == "__main__":
    energy = train(contrastive)
    ll, truth, modes, quality = evaluate(energy)
    print(f"CD-10: test log-likelihood {ll:.3f} (truth {truth:.3f});"
          f" long chains from noise: modes {modes}, near a cluster {quality:.3f}")
    with torch.no_grad():
        pts, _ = grid(6.0, 241)
        e = energy(pts)
    print(f"energy on the grid: data clusters {energy(RING.means.float()).mean():.2f},"
          f" lowest {e.min():.2f} at ({pts[e.argmin(), 0]:.2f}, {pts[e.argmin(), 1]:.2f})")
