"""Exercise 6: a fitted Gaussian mixture with 1, 10 and 50 components, against the N(0, I) prior."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_vae
from s01_acceptance import data, measure
from s08_ex_post import fitted_prior, mixture_samples

train, test, reference = data()
model = fashion_vae(beta=1.0)
with torch.no_grad():
    rebuilds = model.reconstruct(test)
    prior = model.generate(2000, torch.Generator().manual_seed(7), 28)
s = measure(rebuilds, test, prior, reference, train)
print(f"N(0, I)         confident {s['confident']:.3f}  Frechet {s['frechet']:6.2f}")
for k in (1, 10, 50):
    s = measure(rebuilds, test, mixture_samples(model, fitted_prior(model, components=k)),
                reference, train)
    print(f"{k:2d} components   confident {s['confident']:.3f}  Frechet {s['frechet']:6.2f}")
