import math

import torch
from lab.toy2d import mixture
from s06_stack import Flow, fit


def without_logdet(flow, xb):
    """The bug: the base log-density of f(x), with the log-determinant left out."""
    z, _ = flow.to_base(xb)
    return (0.5 * (z**2).sum(1) + math.log(2 * math.pi)).mean()


if __name__ == "__main__":
    mix = mixture("moons")
    train = mix.sample(4000, torch.Generator().manual_seed(0))
    test = mix.sample(4000, torch.Generator().manual_seed(1))
    for name, loss_fn in (("correct loss", None), ("no log-determinant", without_logdet)):
        flow = fit(Flow(), train, loss_fn=loss_fn)
        with torch.no_grad():
            z, logdet = flow.to_base(test)
            samples = flow.sample(4000, torch.Generator().manual_seed(2))
            loss = (loss_fn or (lambda f, x: -f.log_prob(x).mean()))(flow, test)
            print(f"{name:18s} loss {loss:9.3f}"
                  f"  log-likelihood {flow.log_prob(test).mean():9.3f}"
                  f"  spread of f(x) {z.std():.3f}"
                  f"  samples' spread {samples.std():.3f} (data {test.std():.3f})")
