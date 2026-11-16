import torch
from lab.genzoo import fashion_vae
from lab.images import load_fashion
from s01_acceptance import data, measure
from s07_holes import decode
from sklearn.mixture import GaussianMixture


def fitted_prior(model, n=10000, components=10):
    """A Gaussian mixture fitted to the encoder means of n training images."""
    with torch.no_grad():
        means = model.encode(load_fashion()[0][:n])[0].flatten(1).double().numpy()
    return GaussianMixture(components, covariance_type="full", random_state=0).fit(means)


def mixture_samples(model, prior, n=2000):
    z = torch.from_numpy(prior.sample(n)[0]).float()
    return decode(model, z[torch.randperm(n, generator=torch.Generator().manual_seed(6))])


if __name__ == "__main__":
    train, test, reference = data()
    model = fashion_vae(beta=1.0)
    with torch.no_grad():
        rebuilds = model.reconstruct(test)
        from_prior = model.generate(2000, torch.Generator().manual_seed(7), 28)
    from_mixture = mixture_samples(model, fitted_prior(model))
    for name, samples in (("N(0, I) prior", from_prior), ("fitted mixture", from_mixture)):
        s = measure(rebuilds, test, samples, reference, train)
        print(f"{name:14s}: confident {s['confident']:.3f}, Frechet {s['frechet']:.2f}")
