import torch
from lab.flowmatch import ode_sample, straightness
from s01_one_step import flow, quality
from s02_crossing import crossings
from s04_reflow import reflow

if __name__ == "__main__":
    noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(4))
    models = ("flow    ", flow()), ("reflow 1", reflow(1)), ("reflow 2", reflow(2))
    for name, model in models:
        far = ode_sample(model, None, None, 100, x_init=noise)
        one = ode_sample(model, None, None, 1, x_init=noise)
        print(f"{name}: straightness {float(straightness(model, noise).mean()):.4f},"
              f" one step misses by {float(((one - far) ** 2).mean()):.4f},"
              f" crossings {crossings(noise[:400], far[:400]):.4f}")
        for steps in (1, 2):
            x = ode_sample(model, (20000, 2), torch.Generator().manual_seed(1), steps)
            print(f"          {steps} step{'s' if steps > 1 else ' '}: {quality(x)}")
