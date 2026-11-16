import torch
from lab.genzoo import fashion_vae
from s01_acceptance import data, measure
from s04_beta_grid import BETAS
from s08_ex_post import fitted_prior, mixture_samples


def scores(beta, train, test, reference):
    """The four measures with each prior: {"prior": {...}, "mixture": {...}}."""
    model = fashion_vae(beta)
    with torch.no_grad():
        rebuilds = model.reconstruct(test)
        samples = {"prior": model.generate(2000, torch.Generator().manual_seed(7), 28),
                   "mixture": mixture_samples(model, fitted_prior(model))}
    return {k: measure(rebuilds, test, s, reference, train) for k, s in samples.items()}


if __name__ == "__main__":
    train, test, reference = data()
    print("              N(0, I) prior          fitted mixture")
    print("beta  rebuild  confident  Frechet   confident  Frechet")
    for beta in BETAS:
        s = scores(beta, train, test, reference)
        p, m = s["prior"], s["mixture"]
        print(f"{beta:4.2f} {p['rebuild']:8.4f} {p['confident']:10.3f} {p['frechet']:8.2f}"
              f" {m['confident']:11.3f} {m['frechet']:8.2f}")
