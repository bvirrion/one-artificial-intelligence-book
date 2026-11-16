import torch
from lab.vae import iw_log_likelihood
from s01_ae_recall import fashion
from s05_train import trained


def iw_by_hand(model, x, k, generator):
    """log (1/k) sum_i p(x, z_i) / q(z_i | x), with z_i ~ q(z | x)."""
    with torch.no_grad():
        mean, logvar = model.encode(x)
        std = (0.5 * logvar).exp()
        logs = []
        for _ in range(k):
            z = mean + std * torch.randn(mean.shape, generator=generator)
            log_p_z = -0.5 * z**2  # the log 2 pi terms of p and q cancel
            log_q_z = -0.5 * (((z - mean) / std) ** 2 + logvar)
            logs.append(-model.nll(x, model.decode(z)) + (log_p_z - log_q_z).sum(1))
        return torch.logsumexp(torch.stack(logs), 0) - torch.log(torch.tensor(float(k)))


if __name__ == "__main__":
    _, _, vx, _ = fashion()
    model, _ = trained()
    x = vx[:500]
    by_hand = iw_by_hand(model, x, 10, torch.Generator().manual_seed(0)).mean()
    lab = iw_log_likelihood(model, x, torch.Generator().manual_seed(0), k=10).mean()
    print(f"k = 10, by hand {by_hand:.2f}, lab.vae {lab:.2f}")
    print("   k  estimate of log p(x)  above the ELBO")
    elbo = iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=1).mean()
    for k in (1, 10, 100, 1000):
        est = iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=k).mean()
        print(f"{k:4d}  {est:20.2f}  {est - elbo:14.2f}")
