"""Exercise 4: decode prior draws with the inactive latent numbers drawn, and set to 0."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_vae
from lab.vae import gaussian_kl
from s01_acceptance import data
from s07_holes import decode

model = fashion_vae(beta=1.0)
_, test, _ = data()
with torch.no_grad():
    active = gaussian_kl(*model.encode(test)).mean(0).flatten() > 0.01
z = torch.randn(500, 196, generator=torch.Generator().manual_seed(9))
a, b = decode(model, z), decode(model, z * active)
print(f"{int(active.sum())} active latent numbers of 196")
print(f"mean absolute pixel change when the inactive ones are set to 0: {(a - b).abs().mean():.5f}")
print(f"largest change in any pixel: {(a - b).abs().max():.4f}")
