import torch
from lab.vae import gaussian_kl, iw_log_likelihood
from s01_ae_recall import fashion
from s05_train import trained


def elbo_of(model, x, mean, logvar, generator, draws):
    """The ELBO of each image under a given q(z | x) = N(mean, exp(logvar)), from `draws` z."""
    total = 0
    for _ in range(draws):
        z = mean + (0.5 * logvar).exp() * torch.randn(mean.shape, generator=generator)
        total = total - model.nll(x, model.decode(z))
    return total / draws - gaussian_kl(mean, logvar).sum(1)


def refine(model, x, steps=300, lr=0.02, seed=0):
    """Gradient ascent on each image's own ELBO, starting from the encoder's answer."""
    with torch.no_grad():
        mean, logvar = (t.clone().requires_grad_(True) for t in model.encode(x))
    model.requires_grad_(False)
    opt, g = torch.optim.Adam([mean, logvar], lr=lr), torch.Generator().manual_seed(seed)
    for _ in range(steps):
        loss = -elbo_of(model, x, mean, logvar, g, draws=4).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mean.detach(), logvar.detach()


if __name__ == "__main__":
    _, _, vx, _ = fashion()
    model, _ = trained()
    x = vx[:200]
    better = refine(model, x)
    with torch.no_grad():
        amortised = elbo_of(model, x, *model.encode(x), torch.Generator().manual_seed(1), 200)
        refined = elbo_of(model, x, *better, torch.Generator().manual_seed(1), 200)
        log_p = iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=1000)
    print(f"ELBO, encoder's q: {amortised.mean():.2f}; refined q: {refined.mean():.2f};"
          f" log p(x) (k = 1000): {log_p.mean():.2f}")
    print(f"amortisation gap {(refined - amortised).mean():.2f} nats,"
          f" approximation gap {(log_p - refined).mean():.2f} nats")
