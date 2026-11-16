"""Exercise 8: split the rate into the information z carries about x and KL(q(z) || p(z))."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_vae
from lab.images import load_fashion
from s01_acceptance import data
from s03_train import rate_distortion
from s04_beta_grid import BETAS
from s06_aggregate import posterior_draws, ratio_classifier

_, test, _ = data()
held_out = load_fashion()[0][20000:25000]  # training images the ratio classifier never saw
print("beta   rate  KL(q(z) || p(z)), estimated  the rest: information about x")
for beta in BETAS:
    model = fashion_vae(beta)
    rate, _ = rate_distortion(model, test)
    clf, _ = ratio_classifier(model)
    q = posterior_draws(model, held_out, seed=10)
    kl = float(clf.decision_function(torch.cat([q, q**2], 1).numpy()).mean())
    print(f"{beta:4.2f} {rate:6.1f} {kl:28.1f} {rate - kl:30.1f}")
