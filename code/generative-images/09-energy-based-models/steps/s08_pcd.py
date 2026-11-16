import torch
from s03_langevin import langevin
from s06_cd import evaluate, train


def persistent(size=10000, reset=0.05, k=10, step=0.005, seed=0):
    """Chains kept in a buffer between updates; 5 % restart from uniform noise each time."""
    buffer = 6 * torch.rand(size, 2, generator=torch.Generator().manual_seed(seed)) - 3

    def sampler(x, score, g):
        idx = torch.randint(size, (len(x),), generator=g)
        fresh = torch.rand(len(x), 1, generator=g) < reset
        begin = torch.where(fresh, 6 * torch.rand(len(x), 2, generator=g) - 3, buffer[idx])
        out = langevin(score, begin, step, k, g).detach()
        buffer[idx] = out
        return out
    return sampler


if __name__ == "__main__":
    ll, truth, modes, quality = evaluate(train(persistent()))
    print(f"PCD-10: test log-likelihood {ll:.3f} (truth {truth:.3f});"
          f" long chains from noise: modes {modes}, near a cluster {quality:.3f}")
