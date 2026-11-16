import torch
from s01_forward import BETAS, RING, T
from s02_closed_form import ALPHA_BAR, q_sample
from s04_posterior import posterior
from s06_train import trained

K = torch.arange(2, T + 1)
WEIGHT = BETAS[K] / (2 * (1 - BETAS[K]) * (1 - ALPHA_BAR[K]))  # lambda_k, k = 2..T
RATIO = torch.stack([posterior(int(k))[2] for k in K]) / BETAS[K]  # posterior var / beta_k
CONST = (RATIO - 1 - RATIO.log())  # 2 * 0.5 * (r - 1 - ln r): the variance mismatch, d = 2


def bound_terms(model, n=200000, chunk=50000):
    """Monte Carlo estimate of L_(k-1) = lambda_k E|eps - eps_theta|^2 + CONST_k, k = 2..T."""
    g, total, count = torch.Generator().manual_seed(7), torch.zeros(T - 1), torch.zeros(T - 1)
    for _ in range(n // chunk):
        x0, k = RING.sample(chunk, g), torch.randint(2, T + 1, (chunk,), generator=g)
        noise = torch.randn(chunk, 2, generator=g, dtype=torch.float64)
        with torch.no_grad():
            err = ((model(q_sample(x0, k, noise), k / T) - noise.float()) ** 2).sum(1)
        total.index_add_(0, k - 2, err)
        count.index_add_(0, k - 2, torch.ones(chunk))
    return WEIGHT.float() * total / count.clamp(min=1) + CONST.float()


if __name__ == "__main__":
    for k in (2, 10, 100, 500, 1000):
        print(f"step {k:4d}: weight lambda_k {WEIGHT[k - 2]:.3e},"
              f" variance term {CONST[k - 2]:.3e}")
    terms = bound_terms(trained())
    for lo, hi in ((2, 10), (11, 100), (101, 250), (251, 500), (501, 1000)):
        print(f"steps {lo:3d}-{hi:4d}: bound terms sum to"
              f" {terms[lo - 2:hi - 1].sum():.3f} nats")
    print(f"all steps 2 to {T}: {terms.sum():.3f} nats per point; step 2 weighs"
          f" {WEIGHT[0] / WEIGHT[-1]:.1f} times step {T}")
