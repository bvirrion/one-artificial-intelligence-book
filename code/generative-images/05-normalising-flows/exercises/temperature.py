"""Exercise 6: sample the ring flow from a narrower base, z ~ N(0, T^2 I)."""
import _path  # noqa: F401
import torch
from lab.toy2d import mixture, modes_covered
from s06_stack import Flow, fit

mix = mixture("ring8")
flow = fit(Flow(), mix.sample(4000, torch.Generator().manual_seed(0)))
print("T     modes  samples within 3 sd of a mode")
for t in (1.0, 0.8, 0.6, 0.4):
    with torch.no_grad():
        z = t * torch.randn(20000, 2, generator=torch.Generator().manual_seed(2))
        for layer in reversed(flow.layers):
            z = layer.inverse(z)
    cover = modes_covered(z, mix)
    print(f"{t:3.1f}  {cover['modes']:5d}  {cover['quality']:29.3f}")
