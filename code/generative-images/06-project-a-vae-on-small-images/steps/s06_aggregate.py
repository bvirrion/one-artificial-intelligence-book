import torch
from lab.genzoo import fashion_vae
from lab.images import load_fashion
from lab.vae import reparameterise
from sklearn.linear_model import LogisticRegression


def posterior_draws(model, x, seed=3):
    """One z ~ q(z|x) per image: together, draws from the aggregate posterior q(z)."""
    with torch.no_grad():
        mean, logvar = model.encode(x)
    return reparameterise(mean, logvar, torch.Generator().manual_seed(seed)).flatten(1)


def ratio_classifier(model, n=5000):
    """Logistic regression on (z, z^2) telling q(z) from p(z) = N(0, I); its logit
    estimates log q(z) / p(z). Returns the classifier and its held-out accuracy."""
    tx = load_fashion()[0]
    q = posterior_draws(model, tx[:2 * n])
    p = torch.randn(q.shape, generator=torch.Generator().manual_seed(4))
    z, y = torch.cat([q, p]), torch.cat([torch.ones(len(q)), torch.zeros(len(p))])
    feats = torch.cat([z, z**2], 1).numpy()
    train = (torch.arange(len(z)) % 2 == 0).numpy()
    clf = LogisticRegression(max_iter=2000).fit(feats[train], y[train])
    return clf, clf.score(feats[~train], y[~train])


if __name__ == "__main__":
    for beta in (0.25, 1.0, 4.0):
        model = fashion_vae(beta)
        q = posterior_draws(model, load_fashion()[0][:10000])
        var = q.var(0)
        clf, acc = ratio_classifier(model)
        print(f"beta {beta:4.2f}: per latent number, mean within {q.mean(0).abs().max():.2f}"
              f" of 0, variance {var.min():.2f} to {var.max():.2f}\n"
              f"            the classifier tells q(z) from p(z) with accuracy {acc:.3f}")
