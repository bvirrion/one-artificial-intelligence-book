import torch
from lab.toy2d import modes_covered
from s03_langevin import RING, langevin
from s06_cd import evaluate, model_score, train


def short_run(k=20, step=0.005):
    """Every update: fresh chains from uniform noise, k steps, then thrown away."""
    def sampler(x, score, g):
        return langevin(score, 6 * torch.rand(len(x), 2, generator=g) - 3, step, k, g)
    return sampler


def chains(energy, n_steps, seed=2):
    g = torch.Generator().manual_seed(seed)
    x = langevin(model_score(energy), 6 * torch.rand(4000, 2, generator=g) - 3, 0.005, n_steps, g)
    return modes_covered(x, RING)


if __name__ == "__main__":
    energy = train(short_run())
    ll, truth, _, _ = evaluate(energy)
    print(f"short-run training, 20 steps from noise: test log-likelihood {ll:.3f} (truth {truth:.3f})")
    for n_steps in (20, 200, 2000):
        cover = chains(energy, n_steps)
        print(f"  chains of {n_steps:4d} steps from noise: modes {cover['modes']},"
              f" near a cluster {cover['quality']:.3f}, counts {cover['counts']}")
