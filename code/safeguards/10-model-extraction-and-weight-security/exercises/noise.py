"""Exercise 5: instead of rounding, the service adds Gaussian noise of standard deviation sigma to every returned
log-probability. The width found from 300 and from 3,000 prompts."""
import _path  # noqa: F401
import api
import torch
from lab.base_model import base_model

model, _ = base_model("base")
for n in (300, 3000):
    clean = api.API(model)(api.prompts(n))
    for sigma in (0.001, 0.01, 0.05, 0.2):
        g = torch.Generator().manual_seed(1)
        noisy = clean + sigma * torch.randn(clean.shape, generator=g, dtype=torch.float64)
        at, _, drop = api.width(api.centred(noisy))
        print(f"{n:>5} prompts, sigma {sigma:<5}: drop after {at:>3}, by a factor of {drop:,.1f}")
