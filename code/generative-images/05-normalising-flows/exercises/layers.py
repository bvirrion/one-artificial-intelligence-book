"""Exercise 4: more coupling layers on the ring. Do the bridges thin?"""
import _path  # noqa: F401
import torch
from lab.toy2d import mixture, modes_covered
from s06_stack import Flow, fit

mix = mixture("ring8")
train = mix.sample(4000, torch.Generator().manual_seed(0))
test = mix.sample(4000, torch.Generator().manual_seed(1))
print("layers  test log-likelihood  samples within 3 sd of a mode")
for layers in (2, 4, 8, 16):
    flow = fit(Flow(layers=layers), train)
    with torch.no_grad():
        quality = modes_covered(flow.sample(20000, torch.Generator().manual_seed(2)), mix)["quality"]
        print(f"{layers:6d}  {flow.log_prob(test).mean():19.3f}  {quality:29.3f}")
print(f"true density: {mix.log_density(test).mean():.3f}")
