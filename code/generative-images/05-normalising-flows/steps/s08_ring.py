import torch
from lab.toy2d import mixture, modes_covered
from s06_stack import Flow, fit


def report(name, flow, mix, test):
    with torch.no_grad():
        samples = flow.sample(20000, torch.Generator().manual_seed(2))
        cover = modes_covered(samples, mix)
        print(f"{name:6s} test log-likelihood: flow {flow.log_prob(test).mean():7.3f},"
              f" true {mix.log_density(test).mean():7.3f};"
              f"  modes {cover['modes']} of {cover['of']},"
              f" samples within 3 sd of a mode {cover['quality']:.3f}")


if __name__ == "__main__":
    for name in ("moons", "ring8"):
        mix = mixture(name)
        train = mix.sample(4000, torch.Generator().manual_seed(0))
        test = mix.sample(4000, torch.Generator().manual_seed(1))
        report(name, fit(Flow(), train), mix, test)
